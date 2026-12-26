"""Fit a fixed nonnegative spectral model to registered bands.

The model has continuum anchors joined by lines in wavelength, optional excess
columns for narrow or feature bands, and optional bands that stay on their own.
Only the band scales come from the data, so no component can drift to another
meaning. Excess layers are positive residuals above the continuum model, not
calibrated maps of one species.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from astropy.io import fits

EPS = 1e-30


@dataclass(frozen=True)
class Model:
    """Everything that depends on the target. Band names key every mapping."""

    bands: dict  # Name to wavelength in microns, in input order.
    continuum: dict  # Output label to anchor band, short to long.
    features: dict = field(default_factory=dict)  # Output label to its band.
    leaks: dict = field(default_factory=dict)  # (feature band, broad band): response ratio.
    alone: dict = field(default_factory=dict)  # Output label to an isolated band.
    clipped: str | None = None  # Band whose zeros only invalidate its own layer.
    zeros_valid: bool = False
    iterations: int = 200

    @property
    def labels(self):
        return (*self.continuum, *self.features, *self.alone)

    @property
    def anchors(self):
        names = list(self.bands)
        columns = {**self.continuum, **self.features, **self.alone}
        return [names.index(b) for b in columns.values()]


def band_weights(v):
    """Inverse variance per band from the MAD, and that robust sigma."""
    sigma = np.empty(len(v))
    for b, row in enumerate(v):
        sigma[b] = max(1.4826 * np.median(np.abs(row - np.median(row))), EPS)
    q = 1.0 / sigma**2
    return q / q.mean(), sigma


def pixel_weights(v, sigma, rel_floor):
    """Inverse variance with a relative floor for each band and pixel.

    A fixed weight per band lets the brightest band own the loss wherever bands
    differ by large factors in one pixel. The relative term prevents that.
    """
    return 1.0 / np.maximum(sigma[:, None] ** 2 + (rel_floor * v) ** 2, EPS)


def project(v, w, m, n_iter=150, tol=1e-6, check_every=20, floor=1e-9):
    """Weighted nonnegative least squares for all pixels, with the basis fixed."""
    mv = m * v
    h = np.full((w.shape[1], v.shape[1]), 1e-3, dtype=np.float64)
    prev = None
    for it in range(1, n_iter + 1):
        h *= (w.T @ mv) / (w.T @ (m * (w @ h)) + EPS)
        np.maximum(h, floor, out=h)
        if it % check_every == 0 or it == n_iter:
            loss = 0.5 * np.sum(m * (v - w @ h) ** 2)
            if prev is not None and abs(prev - loss) < tol * abs(prev):
                break
            prev = loss
    return h


def positive(model, a):
    return np.isfinite(a) & (a >= 0 if model.zeros_valid else a > 0)


def build_basis(model, sample):
    """Return the spectral matrix in input units, sigma, band scales and count."""
    names, waves = list(model.bands), np.array(list(model.bands.values()))
    x = sample[:, positive(model, sample).all(0)]
    if not x.shape[1]:
        raise ValueError("The sample has no pixel that is valid in every band")
    scales = np.percentile(x, 90.0, axis=1)
    if not (np.isfinite(scales) & (scales > 0)).all():
        raise ValueError("A band has no positive scale")
    sigma = band_weights(x)[1]
    w = np.zeros((len(names), len(model.labels)))
    anchors = model.anchors
    n = len(model.continuum)
    knots = waves[anchors[:n]]
    k = np.clip(np.searchsorted(knots, waves) - 1, 0, n - 2)
    t = np.clip((waves - knots[k]) / (knots[k + 1] - knots[k]), 0, 1)
    shape = np.zeros((len(names), n))
    shape[np.arange(len(names)), k] = 1 - t
    shape[np.arange(len(names)), k + 1] = t
    for band in model.alone.values():
        shape[names.index(band)] = 0
    w[:, :n] = shape * scales[anchors[:n]]
    for j, i in enumerate(anchors[n:], n):
        w[i, j] = scales[i]
        for (source, broad), ratio in model.leaks.items():
            if source == names[i]:
                w[names.index(broad), j] = ratio * scales[i]
    return w, sigma, scales, x.shape[1]


def usable(model, block, coverage=None):
    """Pixels to fit, and those where the clipped band gets no weight.

    StarNet can invent values outside the observation, so a repaired sequence
    needs the original images as coverage.
    """
    both = [block] if coverage is None else [block, coverage]
    skip = list(model.bands).index(model.clipped) if model.clipped else None
    good = np.ones(block.shape[1:], bool)
    dead = np.zeros(block.shape[1:], bool)
    for a in both:
        for i, plane in enumerate(a):
            if i == skip:
                good &= np.isfinite(plane)
                dead |= ~(plane > 0)
            else:
                good &= positive(model, plane)
    return good, dead & good


def load_basis(model, path):
    path = Path(path)
    path = path / "model_basis.npz" if path.is_dir() else path
    with np.load(path, allow_pickle=False) as z:
        saved = tuple(map(str, z["bands"])), tuple(map(str, z["labels"]))
        if saved != (tuple(model.bands), model.labels):
            raise ValueError(f"The basis in {path} belongs to another model")
        # NGC 5134 products named these arrays differently.
        w = z["W_projection"] if "W_projection" in z else z["W"]
        scales = z["scales"] if "scales" in z else z["band_scales"]
        return (
            w.astype(float),
            z["sigma"].astype(float),
            scales.astype(float),
            int(z["sample_pixels"]),
        )


def run(model, paths, dest, basis=None, coverage=None, stride=8, rows=100, floor=0.08):
    """Write one FITS per component, the basis and a report to a new folder.

    `paths` and `coverage` follow the band order of the model. Layers use input
    intensity units at their anchor band.
    """
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(f"Choose a new output folder: {dest}")
    if len(paths) != len(model.bands) or coverage and len(coverage) != len(paths):
        raise ValueError(f"Expected one file for each of {', '.join(model.bands)}")
    files = [fits.open(p, memmap=True) for p in [*paths, *(coverage or [])]]
    try:
        data = [h[0].data for h in files]
        shape = data[0].shape
        if any(a.shape != shape for a in data):
            raise ValueError("Every input must share one canvas")
        data, cover = data[: len(paths)], data[len(paths) :]
        if basis:
            w, sigma, scales, n_sample = load_basis(model, basis)
        else:
            sample = np.stack([a[::stride, ::stride].astype(float) for a in data])
            w, sigma, scales, n_sample = build_basis(model, sample)
        gain = w[model.anchors, np.arange(len(model.labels))]
        dest.mkdir(parents=True)
        np.savez(
            dest / "model_basis.npz",
            W=w,
            sigma=sigma,
            band_scales=scales,
            bands=list(model.bands),
            labels=model.labels,
            wavelengths=list(model.bands.values()),
            sample_pixels=n_sample,
        )
        own = None
        if model.clipped:
            own = list({**model.continuum, **model.features}.values()).index(model.clipped)
        with TemporaryDirectory(dir=dest) as tmp:
            planes = [
                np.memmap(Path(tmp) / str(j), "f4", "w+", shape=shape)
                for j in range(len(model.labels))
            ]
            count = 0
            for y in range(0, shape[0], rows):
                part = np.s_[y : y + rows]
                block = np.stack([a[part].astype(float) for a in data])
                seen = np.stack([a[part].astype(float) for a in cover]) if cover else None
                good, dead = usable(model, block, seen)
                v = block[:, good]
                h = None
                if v.shape[1]:
                    m = pixel_weights(v, sigma, floor)
                    if model.clipped:
                        m[list(model.bands).index(model.clipped), dead[good]] = 0
                    h = project(v, w, m, model.iterations)
                for j, plane in enumerate(planes):
                    layer = np.full(good.shape, np.nan, "f4")
                    if h is not None:
                        layer[good] = (h[j] * gain[j]).astype("f4")
                    if j == own:
                        layer[dead] = np.nan
                    plane[part] = layer
                count += v.shape[1]
            for label, plane in zip(model.labels, planes):
                header = files[0][0].header.copy()
                header["FILTER"] = "MULTIBAND"
                header["COMPONNT"] = label
                header.add_history("Fixed nonnegative spectral model, Toolkit.unmix")
                fits.writeto(dest / f"{label}.fits", np.asarray(plane), header)
            del planes, plane
        report = {
            "inputs": [str(p) for p in paths],
            "coverage": [str(p) for p in coverage or []],
            "basis": str(basis) if basis else "scaled from these inputs",
            "bands": model.bands,
            "continuum": model.continuum,
            "features": model.features,
            "alone": model.alone,
            "leaks": {f"{a} in {b}": r for (a, b), r in model.leaks.items()},
            "band_scales": dict(zip(model.bands, scales.tolist())),
            "sample_pixels": n_sample,
            "projected_pixels": count,
            "iterations": model.iterations,
            "relative_floor": floor,
        }
        (dest / "model.json").write_text(json.dumps(report, indent=2) + "\n")
        return report
    finally:
        for h in files:
            h.close()


# Coordinate descent for signed samples, from N159 51B. It solves the same problem as
# `project`, accepts NaN in some bands and has no lower floor on a component.


def descend(v, w, sigma, anchors, order, floor=0.08):
    """Fit columns of `w` to signed samples. `order` lists the columns of each sweep."""
    n = w.shape[1]
    m = np.isfinite(v)
    z = np.where(m, v, 0)
    weights = m / (sigma[:, None] ** 2 + (floor * z) ** 2)
    cross, rhs = [], []
    for j in range(n):
        idx = np.flatnonzero(w[:, j])
        wm = weights[idx] * w[idx, j, None]
        norm = np.maximum((wm * w[idx, j, None]).sum(0), 1e-16)
        rhs.append((wm * z[idx]).sum(0) / norm)
        others = [k for k in range(n) if k != j and w[idx, k].any()]
        cross.append([(k, (wm * w[idx, k, None]).sum(0) / norm) for k in others])
    h = np.zeros((n, v.shape[1]), "f")
    h[: len(anchors)] = np.maximum(z[anchors], 0)
    full, cols = h, np.arange(h.shape[1])
    for it in range(160):
        check = (it + 1) % 12 == 0 or it == 159
        if check:
            prev = h.copy()
        for j in order:
            q = rhs[j].copy()
            for k, c in cross[j]:
                q -= c * h[k]
            np.maximum(q, 0, out=h[j])
        if check:
            full[:, cols] = h
            keep = np.any(abs(prev - h) > 1e-5 * (1 + h), axis=0)
            if not keep.any():
                break
            cols, h = cols[keep], h[:, keep]
            rhs = [q[keep] for q in rhs]
            cross = [[(k, c[keep]) for k, c in row] for row in cross]
    return full


def signed_layers(model, planes, inside, order, step=4, floor=0.08, threads=5):
    """Components of signed bands in anchor units, NaN outside `inside`, and the basis."""
    sample = np.stack([p[::step, ::step].ravel() for p in planes]).astype("f8")
    w, sigma, _, _ = build_basis(model, sample)
    w, sigma = (w / w.max(0)).astype("f"), sigma.astype("f")
    anchors = model.anchors[: len(model.continuum)]
    out = np.full((w.shape[1], *inside.shape), np.nan, "f")

    def block(y):
        m = inside[y : y + 8]
        if m.any():
            v = np.stack([p[y : y + 8][m] for p in planes])
            out[:, y : y + 8][:, m] = descend(v, w, sigma, anchors, order, floor)

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(block, range(0, len(inside), 8)))
    return out, w, sigma
