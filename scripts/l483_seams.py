"""Relative, display-only background correction for L483, following N159 version 13.

    python -m scripts.l483_seams TARGET_DIR GRID_DIR OUTPUT_DIR F470N F187N
    python -m scripts.l483_seams TARGET_DIR GRID_DIR OUTPUT_DIR --check F115W F200W

The design matrix, robust solver and held-out blocks are those of n159_seams. A band is
compared with a nearby one, one constant per amplifier footprint is fitted in the faint
part of the sky, and only that additive term is removed. The nearby band is a nuisance
predictor and is never subtracted. --check writes the same report and figure, as N159
version 15 did for the blue offset, but no corrected image.

Changes from N159, all from the size of this field:
- six separate dithers, so every exposure has its own footprint
- held-out sky blocks are 21 cells (10 arcsec) wide instead of 42
- the robust scale and the slope penalty follow the data, and the fit starts from the
  slope of the faint sky
- edge_ratio reports the measured step across held-out footprint edges divided by the
  fitted step. Near 1 the offsets are real; near 0 they only follow smooth structure.
"""

import argparse
import json
import warnings
from pathlib import Path

import cv2 as cv
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from scipy import ndimage, sparse

from scripts.n159_seams import design, robust_solve

REFERENCE = {"F470N": "F444W", "F187N": "F200W", "F115W": "F335M", "F200W": "F335M"}
SHORT = {"F115W", "F187N", "F200W"}
STEP, BLOCK = 16, 21


def sample(path, step=STEP):
    """Block medians, coverage and the WCS of the blocks."""
    with fits.open(path) as h:
        a, w = h["DISPLAY"].data.astype("f"), WCS(h["DISPLAY"].header)
    ny, nx = np.array(a.shape) // step
    q = a[: ny * step, : nx * step].reshape(ny, step, nx, step).swapaxes(1, 2).reshape(ny, nx, -1)
    coverage = np.isfinite(q).mean(2)
    med = np.median(np.nan_to_num(q), 2)
    return med, coverage, w.slice((slice(None, None, step),) * 2)


def footprints(root, band, wcs):
    """Amplifier outlines in cells. The slice headers agree with their gwcs."""
    folder = root / {"F470N": "F444W;F470N"}.get(band, band) / "04_stage3"
    t = np.linspace(0, 1, 13, endpoint=False)
    x = np.concatenate([t, t * 0 + 1, 1 - t, t * 0]) * 512 - 0.5
    y = np.concatenate([t * 0, t, t * 0 + 1, 1 - t]) * 2048 - 0.5
    out = []
    for path in sorted(folder.glob("*_tweakreg.fits")):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            camera = WCS(fits.getheader(path, 1))
        out.append(np.column_stack(wcs.world_to_pixel_values(*camera.pixel_to_world_values(x, y))))
    if len(out) != (96 if band in SHORT else 24):
        raise ValueError(f"Incomplete L483 exposure list for {band}")
    return np.array(out)


def held_out(shape):
    y, x = np.indices(shape)
    return (x // BLOCK + 3 * (y // BLOCK)) % 5 == 0


def blocks(z, use):
    """Medians of the held-out sky blocks."""
    y, x = np.indices(z.shape)
    ids = np.where(use & held_out(z.shape), y // BLOCK * 1000 + x // BLOCK, -1)
    return np.array([np.median(z[ids == i]) for i in np.unique(ids[ids >= 0]) if (ids == i).sum() > 100])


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


def fit(m, r, poly, valid):
    """Additive correction per cell and the report measured on held-out blocks."""
    mat, count = design({"m": m, "poly": poly})
    valid = valid & (count > 0.45)
    test = held_out(m.shape)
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
    spread = lambda v: float(np.ptp(np.percentile(blocks(v, valid & quiet), [10, 90])))
    slope += coeff[-1]
    z = m - r - slope * t
    report = {
        "slope": float(1 + slope),
        "robust_scale": float(scale),
        "train_cells": int(use.sum()),
        "held_out_pairs": int(p.size),
        "held_out_blocks": len(blocks(z, valid & quiet)),
        "offset_p01_p99": np.percentile(corr[valid], [1, 99]).tolist(),
        "block_P90_P10_before_after": [spread(z), spread(z - corr)],
        "edge_ratio_vertical_horizontal": edge_ratio(z, corr, good),
        "seam_p50_p90_before": seam(m),
        "seam_p50_p90_after": seam(m - corr),
        "seam_residual_p50_p90_before": seam(z),
        "seam_residual_p50_p90_after": seam(z - corr),
    }
    return corr, z, valid, quiet, report


def upsample(corr, shape, step=STEP):
    y, x = np.indices(shape, dtype="f")
    return cv.remap(corr, (x + 0.5) / step - 0.5, (y + 0.5) / step - 0.5, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)


def figure(path, title, z, corr, valid, quiet):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(17, 6.2), layout="constrained", facecolor="#10131a")
    lo, hi = np.percentile(z[valid & quiet], [2, 98])
    mid = (lo + hi) / 2
    for ax, a, label in zip(axes, [z, z - corr, corr + mid], ["Original", "Relative correction", "Removed offset"]):
        den = ndimage.gaussian_filter(valid.astype("f"), 0.7)
        view = ndimage.gaussian_filter(np.where(valid, a, 0), 0.7) / np.maximum(den, 0.001)
        view[den < 0.5] = np.nan
        ax.imshow(view, origin="lower", vmin=lo, vmax=hi, cmap="gray")
        ax.set_axis_off()
        ax.set_title(label, color="white", fontsize=15)
    fig.suptitle(f"L483    /    {title}    /    same stretch", color="white", fontsize=16)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run(root, grid, out, band, check=False):
    c = REFERENCE[band]
    m, mf, w = sample(grid / f"{band}.fits")
    r, rf, _ = sample(grid / f"{c}.fits")
    corr, z, valid, quiet, report = fit(m, r, footprints(root, band, w), (mf > 0.97) & (rf > 0.97))
    report = {"band": band, "reference": c, "grid_step": STEP, "block_cells": BLOCK, **report}
    report["status"] = "Check only." if check else "Relative, display only. No absolute zero point."
    print(json.dumps(report), flush=True)
    tag = f"{band}_check" if check else band
    (out / f"{tag}.json").write_text(json.dumps(report, indent=2))
    figure(out / f"{tag}_compare.png", f"{band} - {report['slope']:.2f} x {c}", z, corr, valid, quiet)
    ch = w.to_header()
    ch["BUNIT"], ch["STEP"] = "MJy/sr", STEP
    fits.writeto(out / f"{tag}_offset.fits", corr, ch, overwrite=True)
    if check:
        return
    with fits.open(grid / f"{band}.fits") as h:
        h["DISPLAY"].data = h["DISPLAY"].data - upsample(corr, h["DISPLAY"].data.shape)
        h["DISPLAY"].header["HISTORY"] = f"Subtracted {band}_offset.fits, amplifier offsets relative to {c}."
        h["DISPLAY"].header["HISTORY"] = "Display only. No absolute zero point calibration."
        h.writeto(out / f"{band}.fits", overwrite=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("root", "grid", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("bands", nargs="+", choices=list(REFERENCE))
    ap.add_argument("--check", action="store_true", help="report only, write no corrected image")
    args = ap.parse_args()
    cv.setNumThreads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.bands:
        run(args.root, args.grid, args.out, name, args.check)
