"""Relative, display-only correction on the N159 Stage 3 grid. Leave source FITS untouched."""

import argparse
import json
import warnings
from pathlib import Path

import cv2 as cv
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve
from scipy.stats import spearmanr

PAIRS = {"F470N": ("F444W;F470N", "F460M", 8), "F212N": ("F212N", "F210M", 16)}


def source(root, band):
    return root / band / "04_stage3" / f"Proposal 5114_{band}_final_i2d.fits"


def sample(path, step):
    """Median for robust fitting, mean including stars for external checks."""
    a, h = fits.getdata(path, header=True)
    ny, nx = np.array(a.shape) // step
    med, mean, coverage = np.empty((3, ny, nx), dtype="f")
    for j in range(0, ny, 24):
        q = (
            a[j * step : min(j + 24, ny) * step, : nx * step]
            .astype("f")
            .reshape(-1, step, nx, step)
        )
        coverage[j : j + 24] = np.isfinite(q).mean(axis=(1, 3))
        q[~np.isfinite(q)] = 0
        med[j : j + 24] = np.median(q, axis=(1, 3))
        mean[j : j + 24] = q.mean(axis=(1, 3))
    return med, mean, coverage, WCS(h).slice((slice(None, None, step),) * 2)


def footprints(folder, wcs, shape):
    # Paired dithers differ by <1 native pixel. Group them on this 0.5 arcsec grid.
    files = sorted(folder.glob("*_tweakreg.fits"))
    polygons = []
    t = np.linspace(0, 1, 13, endpoint=False)
    x = np.concatenate([t, t * 0 + 1, 1 - t, t * 0]) * 512 - 0.5
    y = np.concatenate([t * 0, t, t * 0 + 1, 1 - t]) * 2048 - 0.5
    for path in files:
        if int(path.name.split("_")[2]) % 2 == 0:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            camera = WCS(fits.getheader(path, 1))
        px, py = wcs.world_to_pixel_values(*camera.pixel_to_world_values(x, y))
        polygons.append(np.column_stack([px, py]))
    return np.array(polygons)


def prepare(root, band, out, local=None):
    b, c, s = PAIRS[band]

    def path(name):
        p = source(root, name)
        return local / p.name if local else p

    m, mean, frac, w = sample(path(b), s)
    r, rmean, rf, rw = sample(path(c), s)
    y, x = np.indices(m.shape)
    u, v = rw.world_to_pixel_values(*w.pixel_to_world_values(x, y))

    def project(a):
        return cv.remap(a, u.astype("f"), v.astype("f"), cv.INTER_LINEAR)

    valid = (frac > 0.97) & (project(rf) > 0.97)
    poly = footprints(source(root, b).parent, w, m.shape)
    if len(poly) != (96 if s == 8 else 384):
        raise ValueError("Incomplete N159 exposure list")
    np.savez(
        out / f"{band}_grid.npz",
        m=m,
        mean=mean,
        r=project(r),
        rmean=project(rmean),
        valid=valid,
        poly=poly,
    )
    print("Prepared", band, len(poly), flush=True)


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


def fit(grid, band):
    mat, count = design(grid)
    m, r = grid["m"], grid["r"]
    y, x = np.indices(m.shape)
    valid = grid["valid"] & (count > 0.45)
    # Hold out entire sky blocks. No values in the test blocks used for fitting.
    test = (x // 42 + 3 * (y // 42)) % 5 == 0
    train = valid & ~test
    quiet = r < np.percentile(r[train], 70)
    use = train & quiet
    # The nearby continuum is a nuisance predictor. Only the additive
    # detector term is subtracted. No per-pixel continuum subtraction.
    scale = 0.08 if band == "F470N" else 0.16
    z = m - r
    zero = np.median(z[use])
    a = mat[use.ravel()]
    t = (r[use] - np.median(r[use])).astype(float)
    a = sparse.hstack([a, t[:, None]], format="csr")
    reg = np.r_[np.full(mat.shape[1], 4.0), 100.0]
    coeff = robust_solve(a, z[use] - zero, np.ones(t.size), reg, scale)
    corr = (mat @ coeff[:-1]).reshape(m.shape)
    corr -= np.median(corr[use])
    corr = np.where(count > 0.25, corr, 0).astype("f")
    # Held-out, 3 arcsec baseline straddling changes in amplifier coverage.
    pairs = []
    for axis in (0, 1):
        ids = np.arange(m.size).reshape(m.shape)
        good = valid & quiet & test
        p = ids[good & np.roll(good, 6, axis)]
        q = np.roll(ids, 6, axis)[good & np.roll(good, 6, axis)]
        cross = abs(mat[p] - mat[q]).sum(axis=1).A1 > 0.35
        pairs.append((p[cross], q[cross]))
    p, q = (np.concatenate(t) for t in zip(*pairs))

    def measure(img):
        change = np.abs(img.ravel()[p] - img.ravel()[q])
        return np.percentile(change, [50, 90]).tolist()

    report = {
        "band": band,
        "train_pixels": int(use.sum()),
        "held_out_pairs": int(p.size),
        "continuum_slope": float(1 + coeff[-1]),
        "correction_p01_p99": np.percentile(corr[valid], [1, 99]).tolist(),
        "seam_p50_p90_before": measure(m),
        "seam_p50_p90_after": measure(m - corr),
        "residual_p50_p90_before": measure(z),
        "residual_p50_p90_after": measure(z - corr),
    }
    return corr, report


def external(grid, wcs, irac, corr):
    # Compare on ~6" scales. Mask bright knots and missing coverage.
    a, h = fits.getdata(irac, header=True)
    y, x = np.indices(corr.shape)
    u, v = WCS(h).world_to_pixel_values(*wcs.pixel_to_world_values(x, y))
    z = cv.remap(a.astype("f"), u.astype("f"), v.astype("f"), cv.INTER_LINEAR)
    ok = grid["valid"] & np.isfinite(z)

    def smooth(a, s=5):
        return cv.GaussianBlur(np.where(ok, a, 0), (0, 0), s)

    weight = smooth(np.ones_like(z))
    ir = smooth(z, 4.8) / np.maximum(smooth(np.ones_like(z), 4.8), 0.001)
    mask = (weight > 0.8) & (ir > 0) & (ir < 1.5) & (x % 10 == 0) & (y % 10 == 0)

    def measure(img):
        b = (smooth(img) / np.maximum(weight, 0.01))[mask]
        ref = ir[mask]
        return [
            float(spearmanr(ref, b).statistic),
            np.round(np.percentile(b, [5, 50, 95]), 3).tolist(),
        ]

    return {
        "samples": int(mask.sum()),
        "metric": "Spearman rho, P05/P50/P95 in MJy/sr",
        "F460M": measure(grid["rmean"]),
        "F470N_before": measure(grid["mean"]),
        "F470N_after": measure(grid["mean"] - corr),
    }


def run(root, band, out, local=None):
    from matplotlib import pyplot as plt

    b, c, s = PAIRS[band]
    path = source(root, b)
    if local:
        path = local / path.name
    grid = dict(np.load(out / f"{band}_grid.npz"))
    corr, report = fit(grid, band)
    image, h = fits.getdata(path, header=True)
    wcs = WCS(h).slice((slice(None, None, s),) * 2)
    if band == "F470N":
        report["SAGE_IRAC2"] = external(grid, wcs, out / "IRAC2.fits", corr)
    y, x = np.indices(corr.shape)
    m, r, valid = grid["m"], grid["r"], grid["valid"]
    z = m - r
    use = valid & (r < np.percentile(r[valid], 65))
    ids = y // 42 * 100 + x // 42
    blocks = []
    for i in np.unique(ids[use]):
        if (i % 100 + 3 * (i // 100)) % 5 == 0:
            sel = use & (ids == i)
            if sel.sum() > 400:
                blocks.append((np.median(z[sel]), np.median(z[sel] - corr[sel])))
    report["test_blocks"] = len(blocks)
    report["block_median_difference_P90_P10_before_after"] = np.ptp(
        np.percentile(blocks, [10, 90], axis=0), axis=0
    ).tolist()
    report["input"] = str(source(root, b))
    report["status"] = (
        "Relative display trial only. No absolute zero point or line flux calibration."
    )
    report["grid_step"] = s
    print(report, flush=True)
    (out / f"{band}.json").write_text(json.dumps(report, indent=2))
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 6.9), layout="constrained", facecolor="#10131a"
    )
    lo, hi = np.percentile(z[valid], [4, 96])
    for ax, a, label in zip(axes, [z, z - corr], ["Original", "Relative correction"]):
        den = ndimage.gaussian_filter(valid.astype("f"), 1.5)
        view = ndimage.gaussian_filter(a * valid, 1.5) / np.maximum(den, 0.001)
        view[den < 0.5] = np.nan
        ax.set_facecolor("#10131a")
        ax.imshow(view, origin="lower", vmin=lo, vmax=hi, cmap="gray")
        ax.set_axis_off()
        ax.set_title(label, color="white", fontsize=15)
    fig.suptitle(
        f"N159    /    {band} − {c}    /    same stretch", color="white", fontsize=17
    )
    fig.savefig(out / f"{band}_compare.png", dpi=130)
    plt.close(fig)
    ch = wcs.to_header()
    ch["BUNIT"] = "MJy/sr"
    ch["STEP"] = s
    ch["HISTORY"] = (
        "Subtract from native image using bilinear interpolation at block centers."
    )
    fits.writeto(out / f"{band}_offset.fits", corr, ch)
    h["BUNIT"] = "MJy/sr"
    h["HISTORY"] = "N159 relative detector background trial. Display only."
    h["HISTORY"] = f"Subtracted {band}_offset.fits. No absolute zero point calibration."
    ny, _nx = image.shape
    with fits.StreamingHDU(str(out / f"{band}_relative.fits"), h) as stream:
        for y0 in range(0, ny, 256):
            part = image[y0 : y0 + 256].astype("f")
            yy, xx = np.indices(part.shape, dtype="f")
            offset = cv.remap(
                corr,
                (xx + 0.5) / s - 0.5,
                (yy + y0 + 0.5) / s - 0.5,
                cv.INTER_LINEAR,
                borderMode=cv.BORDER_REPLICATE,
            )
            stream.write(part - offset)


def siril_copy(root, band, out):
    # Retain the original Siril sampling and zero-coverage mask. Only project
    # the slowly varying offset. The original conversion used MJy/sr / 65535.
    b, _, _ = PAIRS[band]
    index = 4 if band == "F212N" else 8
    data, meta = fits.getdata(root / "Work" / f"R_{index:05}.fits", header=True)
    if meta["FILENAME"] != f"aligned_{b}.fits":
        raise ValueError("Unexpected Siril sequence")
    path = root / "05_Aligned" / meta["FILENAME"]
    aligned, h = fits.getdata(path, header=True)
    roi = np.s_[8000:8080, 7000:7080]
    if data.shape != aligned.shape or not np.allclose(
        data[roi] * 65535, aligned[roi], atol=1e-6
    ):
        raise ValueError("Unexpected Siril normalization")
    corr, ch = fits.getdata(out / f"{band}_offset.fits", header=True)
    corr = corr.astype("f")
    w, rw = WCS(h), WCS(ch)
    h["BITPIX"] = -32
    h["BUNIT"] = "Siril-scaled flux density"
    h["HISTORY"] = (
        f"Display only. {band} relative correction applied to R_{index:05}.fits"
    )
    ny, nx = data.shape
    # TAN to TAN is a projective mapping. Verify the approximation to 0.001 bin.
    y, x = np.mgrid[0 : ny - 1 : 9j, 0 : nx - 1 : 9j]
    u, v = rw.world_to_pixel_values(*w.pixel_to_world_values(x, y))
    pts = np.column_stack([x.ravel(), y.ravel()])
    mapped = np.column_stack([u.ravel(), v.ravel()])
    transform, _ = cv.findHomography(pts, mapped)
    actual = cv.perspectiveTransform(pts[None, :, :], transform)[0]
    if np.max(abs(actual - mapped)) > 0.001:
        raise ValueError("Unexpected offset grid distortion")
    with fits.StreamingHDU(str(out / f"{band}_Siril.fits"), h) as stream:
        for start in range(0, ny, 256):
            a = data[start : start + 256].astype("f")
            matrix = transform @ np.array([[1, 0, 0], [0, 1, start], [0, 0, 1]])
            offset = cv.warpPerspective(
                corr,
                matrix,
                (nx, len(a)),
                flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                borderMode=cv.BORDER_REPLICATE,
            )
            stream.write(np.where(a == 0, np.nan, a - offset / 65535))
    print("Siril", band, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument(
        "out", type=Path, help="New directory containing IRAC2.fits from SAGE tile 22"
    )
    ap.add_argument(
        "--cache", type=Path, help="Optional local copies of Stage 3 mosaics"
    )
    args = ap.parse_args()
    cv.setNumThreads(3)
    for name in PAIRS:
        prepare(args.root, name, args.out, args.cache)
        run(args.root, name, args.out, args.cache)
        siril_copy(args.root, name, args.out)
