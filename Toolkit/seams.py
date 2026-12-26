"""Remove rectangular detector steps by comparing a band with a nearby one.

One constant per amplifier outline is fitted in the faint sky, with the nearby band as a
nuisance predictor that is never subtracted. Whole sky blocks are held out. An edge ratio
near 1 means the steps are real, near 0 that the fit only follows smooth structure.
"""

import json
import warnings

import cv2 as cv
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve

from . import layers


def design(grid):
    """Approximate the weighted mixture of detector footprints in each bin."""
    shape = grid["m"].shape
    indices, columns, weights = [], [], []
    for j, poly in enumerate(grid["poly"]):
        x0, y0 = np.maximum(np.floor(poly.min(axis=0)).astype(int) - 4, 0)
        x1, y1 = np.minimum(np.ceil(poly.max(axis=0)).astype(int) + 5, shape[::-1])
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv.fillPoly(mask, [np.int32(np.round(16 * (poly - [x0, y0])))], 255, shift=4)
        win = cv.GaussianBlur(mask.astype("f") / 255, (7, 7), 0.95)
        y, x = np.where(win > 0.015)
        indices.append((y + y0) * shape[1] + x + x0)
        columns.append(np.full(x.size, j))
        weights.append(win[y, x])
    matrix = sparse.csr_matrix(
        (np.concatenate(weights), (np.concatenate(indices), np.concatenate(columns))),
        shape=(np.prod(shape), len(weights)),
    )
    weight = matrix.sum(axis=1).A1
    matrix = sparse.diags(1 / np.maximum(weight, 0.01)) @ matrix
    return matrix.astype(float), weight.reshape(shape)


def robust_solve(a, b, weight, reg, scale):
    coeff = np.zeros(a.shape[1])
    for _ in range(9):
        resid = b - a @ coeff
        w = weight / np.hypot(1, resid / scale)
        normal = a.T @ sparse.diags(w)
        coeff = spsolve(normal @ a + sparse.diags(reg), normal @ b)
    return coeff


def sample(path, step=16):
    """Block medians, coverage and the WCS of the blocks."""
    a, _, head = layers.read(path)
    w = WCS(head)
    ny, nx = np.array(a.shape) // step
    q = a[: ny * step, : nx * step].reshape(ny, step, nx, step).swapaxes(1, 2).reshape(ny, nx, -1)
    coverage = np.isfinite(q).mean(2)
    med = np.median(np.nan_to_num(q), 2)
    return med, coverage, w.slice((slice(None, None, step),) * 2)


def footprints(paths, wcs):
    """Amplifier outlines in cells, from the headers of the registered slices."""
    t = np.linspace(0, 1, 13, endpoint=False)
    x = np.concatenate([t, t * 0 + 1, 1 - t, t * 0]) * 512 - 0.5
    y = np.concatenate([t * 0, t, t * 0 + 1, 1 - t]) * 2048 - 0.5
    out = []
    for path in sorted(paths):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            camera = WCS(fits.getheader(path, 1))
        out.append(np.column_stack(wcs.world_to_pixel_values(*camera.pixel_to_world_values(x, y))))
    return np.array(out)


def held_out(shape, block):
    """One sky block in five."""
    y, x = np.indices(shape)
    return (x // block + 3 * (y // block)) % 5 == 0


def blocks(z, use, block):
    """Medians of the held-out sky blocks."""
    y, x = np.indices(z.shape)
    ids = np.where(use & held_out(z.shape, block), y // block * 1000 + x // block, -1)
    return np.array(
        [np.median(z[ids == i]) for i in np.unique(ids[ids >= 0]) if (ids == i).sum() > 100]
    )


def edge_ratio(z, corr, good, lags=(3, 6), least=0.008):
    """Median measured over fitted step, along each axis, between cells a few apart."""
    out = []
    for axis in (0, 1):
        ratio = []
        for lag in lags:
            dc, dz = (a - np.roll(a, lag, axis) for a in (corr, z))
            use = good & np.roll(good, lag, axis) & (abs(dc) > least)
            ratio.append(dz[use] / dc[use])
        ratio = np.concatenate(ratio)
        out.append(float(np.median(ratio)) if ratio.size else None)
    return out


def fit(m, r, poly, valid, block=21):
    """Additive correction per cell and the report measured on held-out blocks."""
    mat, count = design({"m": m, "poly": poly})
    valid = valid & (count > 0.45)
    test = held_out(m.shape, block)
    quiet = r < np.percentile(r[valid & ~test], 70)
    use = valid & ~test & quiet
    z = m - r
    t = (r - np.median(r[use])).astype(float)
    # Start from the slope of the faint sky so that its color is not taken for an offset.
    slope = np.polyfit(t[use], z[use], 1)[0]
    z = z - slope * t
    scale = 0.12 * np.ptp(np.percentile(z[use], [10, 90]))
    zero = np.median(z[use])
    a = sparse.hstack([mat[use.ravel()], t[use][:, None]], format="csr")
    reg = np.r_[np.full(mat.shape[1], 4.0), 1e-3 * (t[use] ** 2).sum()]
    coeff = robust_solve(a, z[use] - zero, np.ones(use.sum()), reg, scale)
    corr = (mat @ coeff[:-1]).reshape(m.shape)
    corr -= np.median(corr[use])
    corr = np.where(count > 0.25, corr, 0).astype("f")
    ids, pairs = np.arange(m.size).reshape(m.shape), []
    good = valid & quiet & test
    for axis in (0, 1):
        both = good & np.roll(good, 6, axis)
        p, q = ids[both], np.roll(ids, 6, axis)[both]
        cross = abs(mat[p] - mat[q]).sum(axis=1).A1 > 0.35
        pairs.append((p[cross], q[cross]))
    p, q = (np.concatenate(v) for v in zip(*pairs))
    seam = lambda v: np.percentile(abs(v.ravel()[p] - v.ravel()[q]), [50, 90]).tolist()
    spread = lambda v: float(np.ptp(np.percentile(blocks(v, valid & quiet, block), [10, 90])))
    slope += coeff[-1]
    z = m - r - slope * t
    report = {
        "slope": float(1 + slope),
        "robust_scale": float(scale),
        "train_cells": int(use.sum()),
        "held_out_pairs": int(p.size),
        "held_out_blocks": len(blocks(z, valid & quiet, block)),
        "offset_p01_p99": np.percentile(corr[valid], [1, 99]).tolist(),
        "block_P90_P10_before_after": [spread(z), spread(z - corr)],
        "edge_ratio_vertical_horizontal": edge_ratio(z, corr, good),
        "seam_p50_p90_before": seam(m),
        "seam_p50_p90_after": seam(m - corr),
        "seam_residual_p50_p90_before": seam(z),
        "seam_residual_p50_p90_after": seam(z - corr),
    }
    return corr, z, valid, quiet, report


def upsample(corr, shape, step=16):
    y, x = np.indices(shape, dtype="f")
    return cv.remap(
        corr,
        (x + 0.5) / step - 0.5,
        (y + 0.5) / step - 0.5,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )


def compare_figure(path, title, z, corr, valid, quiet):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(17, 6.2), layout="constrained", facecolor="#10131a")
    lo, hi = np.percentile(z[valid & quiet], [2, 98])
    mid = (lo + hi) / 2
    for ax, a, label in zip(
        axes, [z, z - corr, corr + mid], ["Original", "Relative correction", "Removed offset"]
    ):
        den = ndimage.gaussian_filter(valid.astype("f"), 0.7)
        view = ndimage.gaussian_filter(np.where(valid, a, 0), 0.7) / np.maximum(den, 0.001)
        view[den < 0.5] = np.nan
        ax.imshow(view, origin="lower", vmin=lo, vmax=hi, cmap="gray")
        ax.set_axis_off()
        ax.set_title(label, color="white", fontsize=15)
    fig.suptitle(f"{title}    /    same stretch", color="white", fontsize=16)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def correct(band, reference, slices, dest, check=False, block=21):
    """Fit one constant per amplifier outline against a nearby band and subtract only that.

    `check` writes the report, the figure and the offsets, but no corrected image.
    """
    dest.mkdir(parents=True, exist_ok=True)
    m, mf, w = sample(band)
    r, rf, _ = sample(reference)
    valid = (mf > 0.97) & (rf > 0.97)
    corr, z, valid, quiet, report = fit(m, r, footprints(slices, w), valid, block)
    name, other = band.stem, reference.stem
    report = {"band": name, "reference": other, "grid_step": 16, "block_cells": block, **report}
    report["status"] = "Check only." if check else "Relative, display only. No absolute zero point."
    print(json.dumps(report), flush=True)
    tag = f"{name}_check" if check else name
    (dest / f"{tag}.json").write_text(json.dumps(report, indent=2))
    title = f"{name} - {report['slope']:.2f} x {other}"
    compare_figure(dest / f"{tag}_compare.png", title, z, corr, valid, quiet)
    head = w.to_header()
    head["BUNIT"], head["STEP"] = "MJy/sr", 16
    fits.writeto(dest / f"{tag}_offset.fits", corr, head, overwrite=True)
    if not check:
        a = layers.read(band)[0]
        note = f"Subtracted amplifier offsets relative to {other}. Display only."
        layers.replace(band, dest / f"{name}.fits", a - upsample(corr, a.shape), note)
    return corr
