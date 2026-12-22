"""Small-scale, signed F212N/F470N continuum-subtraction sensitivity test.

This is a diagnostic, not a calibrated H2 map. Three simple continuum-colour
assumptions are compared on the high-quality cropped StarNet images. The saved
spread is disagreement between models, *not* a statistical error or S/N.
Original R_*.fits determine actual coverage; positive and negative residuals
are retained. Run before attempting any full-frame component projection.
"""

import argparse
import json
import re
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from scripts.run_n159_constrained_nmf import (
    H2_212_LEAK_IN_F210M, H2_470_LEAK_IN_F460M,
)


TARGET = "Proposal 5114"
USED_BANDS = (1, 2, 3, 4, 5, 7, 8, 9)
LAMBDA = {1: 1.154, 2: 1.404, 3: 2.093, 4: 2.120,
          5: 2.996, 7: 3.621, 8: 4.707, 9: 4.624}
MODELS = ("flat", "near_color", "wide_color")


def _crop_origin(crop_header, full_shape):
    history = crop_header.get("HISTORY", [])
    for entry in reversed(list(history)):
        match = re.search(r"Crop \(x=(\d+), y=(\d+), w=(\d+), h=(\d+)\)", str(entry))
        if match:
            x, y_bottom, width, height = map(int, match.groups())
            y_top = full_shape[0] - y_bottom - height
            if (height, width) != (crop_header["NAXIS2"], crop_header["NAXIS1"]):
                raise ValueError("裁切歷史與裁切影像尺寸不符。")
            if x < 0 or y_top < 0 or x + width > full_shape[1]:
                raise ValueError("裁切區超出原始全域影像。")
            return x, y_top
    raise ValueError("裁切 FITS 缺少 Siril Crop history，無法查證原始 coverage。")


def _binned_band(starless, original, x0, y0, shape, stride, min_fraction=0.75):
    """Area-average only genuinely observed, positive pixels in each bin."""
    out_h, out_w = shape[0] // stride, shape[1] // stride
    result = np.full((out_h, out_w), np.nan, dtype=np.float32)
    valid_fraction = np.zeros((out_h, out_w), dtype=np.float32)
    for oy in range(0, out_h, 64):
        ey = min(oy + 64, out_h)
        crop_sl = np.s_[oy * stride:ey * stride, :out_w * stride]
        full_sl = np.s_[y0 + oy * stride:y0 + ey * stride, x0:x0 + out_w * stride]
        star = np.asarray(starless[crop_sl])
        observed = np.asarray(original[full_sl])
        good = np.isfinite(star) & (star > 0) & np.isfinite(observed) & (observed > 0)
        blocks = np.where(good, star, 0.0).reshape(ey - oy, stride, out_w, stride)
        counts = good.reshape(ey - oy, stride, out_w, stride).sum(axis=(1, 3))
        means = blocks.sum(axis=(1, 3), dtype=np.float64) / np.maximum(counts, 1)
        enough = counts >= min_fraction * stride * stride
        result[oy:ey] = np.where(enough, means, np.nan)
        valid_fraction[oy:ey] = counts / (stride * stride)
    return result, valid_fraction


def _colour_ratio(images, blue, red, off, on):
    """Power-law F_nu slope from two bands, extrapolated over a short gap."""
    slope = (np.log(images[red]) - np.log(images[blue])) / np.log(LAMBDA[red] / LAMBDA[blue])
    return np.exp(np.clip(slope, -6.0, 6.0) * np.log(LAMBDA[on] / LAMBDA[off]))


def _line_residual(on, off, continuum_ratio, leakage):
    """Solve on=C_on+L, off=C_on/k+leakage*L for signed L."""
    return (on - continuum_ratio * off) / (1.0 - continuum_ratio * leakage)


def _contrasts(images, line):
    if line == "212":
        on, off, leakage = 4, 3, H2_212_LEAK_IN_F210M
        near, wide = (2, 5), (1, 5)
    elif line == "470":
        on, off, leakage = 8, 9, H2_470_LEAK_IN_F460M
        near, wide = (7, 9), (5, 9)
    else:
        raise ValueError(f"未知線波段：{line}")
    ratios = (
        1.0,
        _colour_ratio(images, *near, off, on),
        _colour_ratio(images, *wide, off, on),
    )
    return np.stack([_line_residual(images[on], images[off], k, leakage)
                     for k in ratios]).astype(np.float32)


def _summarize(models):
    finite = np.all(np.isfinite(models), axis=0)
    if not finite.any():
        raise ValueError("沒有三種模型共同有效的像素。")
    arrays = models[:, finite]
    median = np.median(arrays, axis=0)
    spread = (np.max(arrays, axis=0) - np.min(arrays, axis=0)) / 2
    same_sign = np.all(arrays > 0, axis=0) | np.all(arrays < 0, axis=0)
    detail = {
        "valid_bins": int(finite.sum()),
        "same_sign_fraction": float(same_sign.mean()),
        "positive_all_models_fraction": float(np.all(arrays > 0, axis=0).mean()),
        "median_residual_p10_p50_p90": [float(v) for v in np.percentile(median, (10, 50, 90))],
        "model_half_range_p50_p90": [float(v) for v in np.percentile(spread, (50, 90))],
        "models": {},
        "tile_baselines": _tile_baselines(np.where(finite, np.median(models, axis=0), np.nan)),
    }
    for name, row in zip(MODELS, arrays):
        detail["models"][name] = {
            "positive_fraction": float((row > 0).mean()),
            "p10_p50_p90": [float(v) for v in np.percentile(row, (10, 50, 90))],
        }
    return detail


def _tile_baselines(plane, tiles=8):
    """Quantify spatial baseline variation; it may include real diffuse sky."""
    height, width = plane.shape
    medians = []
    robust_scatter = []
    for iy in range(tiles):
        for ix in range(tiles):
            values = plane[iy * height // tiles:(iy + 1) * height // tiles,
                           ix * width // tiles:(ix + 1) * width // tiles]
            values = values[np.isfinite(values)]
            if len(values) < 100:
                continue
            median = np.median(values)
            medians.append(median)
            robust_scatter.append(1.4826 * np.median(np.abs(values - median)))
    return {
        "n_tiles": len(medians),
        "tile_median_p10_p50_p90": [float(v) for v in np.percentile(medians, (10, 50, 90))],
        "median_within_tile_mad": float(np.median(robust_scatter)),
        "warning": "tile variation mixes background offsets and real diffuse emission",
    }


def _write_preview(models_by_line, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 5, figsize=(19, 8), constrained_layout=True)
    for row, (line, models) in enumerate(models_by_line.items()):
        finite = np.all(np.isfinite(models), axis=0)
        median = np.where(finite, np.median(models, axis=0), np.nan)
        spread = np.where(finite, (np.max(models, axis=0) - np.min(models, axis=0)) / 2, np.nan)
        contrast = np.nanpercentile(np.abs(median), 95)
        for col, (title, panel) in enumerate(zip((*MODELS, "median signed", "model half-range"),
                                                 (*models, median, spread))):
            ax = axes[row, col]
            if col == 4:
                ax.imshow(panel, origin="lower", cmap="magma", vmin=0,
                          vmax=max(float(np.nanpercentile(spread, 95)), 1e-30))
            else:
                ax.imshow(panel, origin="lower", cmap="coolwarm", vmin=-contrast, vmax=contrast)
            ax.set_title(f"{line}: {title}")
            ax.axis("off")
        # Fraction of bins positive under all models is in report.json; no
        # positivity clipping is applied to the scientific residual images.
    fig.savefig(output / "signed_ab_preview.png", dpi=120)
    plt.close(fig)


def run(target=TARGET, work_dir="Work", output="09_LineContrast_AB_crop", stride=8):
    base = Path(config.ROOT_DIR) / target
    work = Path(work_dir)
    if not work.is_absolute():
        work = base / work
    destination = Path(output)
    if not destination.is_absolute():
        destination = base / destination
    if destination.exists():
        raise FileExistsError(f"拒絕覆寫既有診斷：{destination}")
    if stride < 1:
        raise ValueError("stride 必須大於零。")

    with ExitStack() as stack:
        originals = {}
        cropped = {}
        for band in USED_BANDS:
            originals[band] = stack.enter_context(
                fits.open(work / f"R_{band:05d}.fits", memmap=True)
            )[0].data
            cropped[band] = stack.enter_context(
                fits.open(work / f"cropped_starless_R_{band:05d}.fits", memmap=True)
            )[0].data
        full_shape = originals[1].shape
        crop_shape = cropped[1].shape
        if any(a.shape != full_shape for a in originals.values()):
            raise ValueError("全域原圖尺寸不一致。")
        if any(a.shape != crop_shape for a in cropped.values()):
            raise ValueError("裁切無星圖尺寸不一致。")
        header = fits.getheader(work / "cropped_starless_R_00001.fits")
        x0, y0 = _crop_origin(header, full_shape)
        images = {}
        for band in USED_BANDS:
            images[band], _ = _binned_band(
                cropped[band], originals[band], x0, y0, crop_shape, stride
            )
            print(f"Binned R_{band:05d}", flush=True)

    models_by_line = {line: _contrasts(images, line) for line in ("212", "470")}
    report = {
        "input": str(work), "crop_shape": list(crop_shape), "full_origin_xy": [x0, y0],
        "bin_size": stride, "minimum_observed_fraction_per_bin": 0.75,
        "models": list(MODELS),
        "definition": "signed on-band excess after continuum colour and filter-overlap correction",
        "warning": "model half-range is continuum-model sensitivity, not statistical error or H2 significance",
        "observed_bins_per_band": {str(band): int(np.isfinite(images[band]).sum())
                                   for band in USED_BANDS},
        "line_212": _summarize(models_by_line["212"]),
        "line_470": _summarize(models_by_line["470"]),
    }
    destination.mkdir(parents=True)
    for line, models in models_by_line.items():
        for model, plane in zip(MODELS, models):
            out_header = fits.Header()
            out_header["BUNIT"] = "Siril-scaled flux density"
            out_header["LINEBAND"] = line
            out_header["CONTMOD"] = model
            out_header["BINNING"] = stride
            out_header["CROPX"] = x0
            out_header["CROPY"] = y0
            out_header.add_history("Signed excess diagnostic; not calibrated H2 line flux")
            fits.writeto(destination / f"{line}_{model}_signed.fits", plane, out_header)
        median = np.median(models, axis=0).astype(np.float32)
        spread = ((np.max(models, axis=0) - np.min(models, axis=0)) / 2).astype(np.float32)
        out_header["CONTMOD"] = "median"
        fits.writeto(destination / f"{line}_median_signed.fits", median, out_header)
        out_header["CONTMOD"] = "half-range"
        out_header["BUNIT"] = "Siril-scaled flux density"
        out_header.add_history("Continuum-model sensitivity only; not a noise uncertainty")
        fits.writeto(destination / f"{line}_model_half_range.fits", spread, out_header)
    _write_preview(models_by_line, destination)
    (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return destination


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", default=TARGET)
    ap.add_argument("--work-dir", default="Work")
    ap.add_argument("--output", default="09_LineContrast_AB_crop")
    ap.add_argument("--stride", type=int, default=8)
    args = ap.parse_args()
    run(args.target, args.work_dir, args.output, args.stride)


if __name__ == "__main__":
    main()
