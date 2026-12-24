"""IC 2163 trial. Fit nonnegative spectra to signed data on the analysis grid."""

import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.optimize import linear_sum_assignment

from scripts.ic2163_grid import BANDS


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def nnls(x, b):
    """Exact small NNLS via active sets, including the all-zero solution."""
    n, k = len(x), len(b)
    ans = np.zeros((n, k))
    best = np.zeros(n)
    for mask in range(1, 1 << k):
        inds = np.flatnonzero(mask & (1 << np.arange(k)))
        a = b[inds]
        c = x @ np.linalg.pinv(a)
        gain = np.sum(c * (x @ a.T), axis=1)
        use = (c.min(1) >= 0) & (gain > best)
        ans[use] = 0
        ans[np.ix_(use, inds)] = c[use]
        best[use] = gain[use]
    return ans


def hals(x, k, seed):
    """Blind joint baseline. Alternating nonnegative coordinate descent."""
    rng = np.random.default_rng(seed)
    b = unit(rng.random((k, x.shape[1])))
    h = np.zeros((len(x), k))
    for _ in range(200):
        cross = x @ b.T
        gram = b @ b.T
        for i in range(k):
            h[:, i] = np.maximum(0, h[:, i] + cross[:, i] - h @ gram[:, i])
        cross = h.T @ x
        gram = h.T @ h
        for i in range(k):
            b[i] = np.maximum(
                0, b[i] + (cross[i] - gram[i] @ b) / max(gram[i, i], 1e-12)
            )
        lengths = np.linalg.norm(b, axis=1)
        assert lengths.min() > 0
        b /= lengths[:, None]
        h *= lengths
    return b


def templates(x):
    """Estimate optical and mid-IR color sequences only from bright training pixels."""
    ends = []
    for idx, a in enumerate([x[:, :4], x[:, 4:]]):
        z = a.sum(1)
        lo, hi = np.percentile(z, [60, 99.8])
        a = a[(a.min(1) > 0) & (z > lo) & (z < hi)]
        ratio = a[:, 1] / a[:, 3] if idx == 0 else a[:, 2] / a[:, 0]
        quant = np.percentile(ratio, [2, 45, 55, 98])
        a = a / a.sum(1, keepdims=True)
        for use in (
            ratio <= quant[0],
            (ratio > quant[1]) & (ratio < quant[2]),
            ratio >= quant[3],
        ):
            v = np.median(a[use], axis=0)
            ends.append(v / v.sum())
    red, mid, blue, low, _, high = ends
    return np.stack((blue, mid, red)), np.stack((low, high))


def anchored(x, three):
    h, m = templates(x)
    if not three:
        h = h[[0, 2]]
    b = np.zeros((len(h) + 2, 7))
    b[:-2, :4] = h
    b[-2:, 4:] = m
    return b


def project(x, b, split):
    if split:
        a = b[:-2, :4]
        obs = x[:, :4]
        if split == "split5_reg":
            # Penalize optical weights after normalizing the weighted basis.
            a = np.hstack([a, np.diag(np.linalg.norm(a, axis=1)) * np.sqrt(0.03)])
            obs = np.pad(obs, ((0, 0), (0, len(a))))
        return np.column_stack([nnls(obs, a), nnls(x[:, 4:], b[-2:, 4:])])
    return nnls(x, b)


def measure(z, b, split):
    resid = z - project(z, b, split) @ b

    def error(sl):
        return float(np.linalg.norm(resid[:, sl]) / np.linalg.norm(z[:, sl]))

    return {
        "all": error(slice(None)),
        "hst": error(slice(0, 4)),
        "miri": error(slice(4, None)),
    }


def compare(z, reference, variants, split):
    ref = unit(reference)
    maps = project(z, ref, split)
    cosine = []
    correlations = []
    for v in variants:
        v = unit(v)
        v = v[linear_sum_assignment(-ref @ v.T)[1]]
        cosine.append(np.sum(v * ref, 1))
        a = project(z, v, split)
        correlations.append([np.corrcoef(i, j)[0, 1] for i, j in zip(maps.T, a.T)])
    return {
        "min_cosine": np.min(cosine, 0).tolist(),
        "min_map_r": np.min(correlations, 0).tolist(),
    }


def run(d):
    with fits.open(d / "analysis.fits") as h:
        hdr = h["F555W"].header.copy()
        ok = h["FOOTPRINT"].data > 0
        sky = h["GAIA_ARC"].data[ok] > 2
        x = np.stack([h[b].data[ok] for b in BANDS], 1).astype(float)
    assert np.isfinite(x).all()
    ycol, xcol = np.nonzero(ok)
    block = (xcol // 80 + 2 * (ycol // 80)) % 5
    train = sky & (block != 0)
    test = sky & (block == 0)
    # Balance filter amplitudes and limit the influence of noisy filters.
    noise = np.array([0.00873, 0.00809, 0.00389, 0.00539, 0.040, 0.150, 0.117])
    scale = np.hypot(np.percentile(x[train], 80, axis=0), 5 * noise)
    z = x / scale
    length = np.linalg.norm(z, axis=1)
    zz = z / np.hypot(1, length[:, None])
    usable = (length > 0.45) & (length < np.percentile(length[train], 99.7))
    rng = np.random.default_rng(2163)
    tr = zz[rng.choice(np.flatnonzero(train & usable), 12000, replace=False)]
    val = zz[test & usable]
    probe = val[::7]
    info = {
        "bands": BANDS,
        "valid": len(z),
        "train": int(train.sum()),
        "test_pixels": len(val),
        "scale": scale.tolist(),
        "noise_floor": noise.tolist(),
        "models": {},
    }
    mean = tr.mean(0)
    _, s, axes = np.linalg.svd(tr - mean, full_matrices=False)
    info["pca"] = {
        "mean": mean.tolist(),
        "variance": (s * s / np.sum(s * s)).tolist(),
        "axes": axes.tolist(),
    }
    print("PCA", np.round(info["pca"]["variance"], 4), flush=True)

    def save(name, images):
        hd = [fits.PrimaryHDU()]

        def layer(key, a, unit):
            plane = np.full(ok.shape, np.nan, "f4")
            plane[ok] = a
            h = fits.ImageHDU(plane, hdr, name=key)
            h.header["BUNIT"] = unit
            hd.append(h)

        for key, a, u in images:
            layer(key, a, u)
        for key, mask in [
            ("FOOTPRINT", np.ones(len(z), bool)),
            ("TEST", test & usable),
        ]:
            plane = np.zeros(ok.shape, "uint8")
            plane[ok] = mask
            h = fits.ImageHDU(plane, hdr, name=key)
            del h.header["BUNIT"]
            hd.append(h)
        fits.HDUList(hd).writeto(d / (name + ".fits"), checksum=True)

    save(
        "pca", [(f"PC{i + 1}", a, "1") for i, a in enumerate(((zz - mean) @ axes.T).T)]
    )
    for name, k in [
        ("split4", 4),
        ("split5", 5),
        ("split5_reg", 5),
        ("joint3", 3),
        ("joint4", 4),
        ("joint5", 5),
    ]:
        split = name if name.startswith("split") else None
        if split:
            b = anchored(x[train], k == 5) / scale
            variants = [
                anchored(x[train & (block != i)], k == 5) / scale for i in range(1, 5)
            ]
            keys = (
                ["BLUE"] + (["MID"] if k == 5 else []) + ["RED", "MIR_LOW", "MIR_HIGH"]
            )
        else:
            runs = [hals(tr, k, seed) for seed in range(5)]
            # Select only on training loss.
            runs.sort(key=lambda q: measure(tr, q, False)["all"])
            b, *variants = runs
            keys = [f"NMF{i + 1}" for i in range(k)]
        basis = b * scale
        basis /= basis.sum(1, keepdims=True)
        b = basis / scale
        stats = dict(
            keys=keys,
            basis=basis.tolist(),
            error=measure(val, b, split),
            condition=float(np.linalg.cond(unit(b))),
            **compare(probe, b, variants, split),
        )
        if split:
            check = z[test & usable][::5]
            amp = np.linalg.norm(check[:, :4], axis=1)
            check = check[(amp > 1) & (amp < 5)]
            sim = (
                check
                + np.random.default_rng(42).normal(size=check.shape) * noise / scale
            )

            def optical_fraction(a, b=b, split=split):
                q = project(a, b, split)[:, :-2]
                return q / q.sum(1, keepdims=True)

            stats["jitter_mae"] = (
                abs(optical_fraction(check) - optical_fraction(sim)).mean(0).tolist()
            )
            stats["jitter_n"] = len(sim)
        info["models"][name] = stats
        print(
            name,
            stats["error"],
            "r",
            np.round(stats["min_map_r"], 3),
            "cond",
            round(stats["condition"], 1),
            flush=True,
        )
        coef = np.vstack(
            [project(z[i : i + 50000], b, split) for i in range(0, len(z), 50000)]
        )
        images = [(key, c, "MJy/sr") for key, c in zip(keys, coef.T)]
        if split:
            for sl in [slice(None, -2), slice(-2, None)]:
                total = coef[:, sl].sum(1)
                strong = np.linalg.norm(coef[:, sl] @ basis[sl] / noise, axis=1) > 10
                for key, c in zip(keys[sl], coef[:, sl].T):
                    images.append(
                        (
                            "FR_" + key,
                            np.divide(
                                c, total, where=strong, out=np.full_like(c, np.nan)
                            ),
                            "1",
                        )
                    )
        images.extend(
            ("RES_" + key, r, "MJy/sr") for key, r in zip(BANDS, (x - coef @ basis).T)
        )
        save(name, images)
    (d / "fit.json").write_text(json.dumps(info, indent=2, allow_nan=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
