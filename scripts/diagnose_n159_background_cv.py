"""Cross-validate per-exposure additive background surfaces on one N159 ROI.

For each filter, compare exposure i with exposure 1 at identical sky pixels.
Fit a constant or a plane to median differences in alternating 32-pixel tiles;
the other tiles are held out for validation. This avoids declaring the whole
extended nebula to be empty sky. It does not determine the absolute sky level
between *different* filters and must not be used as a line-flux calibration.
No Stage 3 source files are changed.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from scripts.diagnose_n159_split_half import (
    FILTERS, LEAKAGE, TARGET, _coadd_exposure, _exposure_number,
    _files_for_filter, _line_contrast, _preview, _repeatability,
)


def _tile_samples(difference, tile=32):
    height, width = difference.shape
    rows = []
    for iy, y0 in enumerate(range(0, height, tile)):
        for ix, x0 in enumerate(range(0, width, tile)):
            block = difference[y0:min(y0 + tile, height), x0:min(x0 + tile, width)]
            good = np.isfinite(block)
            if good.sum() < 0.5 * block.size:
                continue
            x = 2 * (x0 + block.shape[1] / 2) / width - 1
            y = 2 * (y0 + block.shape[0] / 2) / height - 1
            rows.append((x, y, float(np.median(block[good])), (ix + iy) % 2 == 0))
    if len(rows) < 20:
        raise ValueError("有效重疊 tiles 不足，不能交叉驗證背景。")
    return np.asarray(rows, dtype=float)


def _robust_plane(xy, values):
    matrix = np.column_stack((np.ones(len(values)), xy))
    beta = np.linalg.lstsq(matrix, values, rcond=None)[0]
    for _ in range(8):
        residual = values - matrix @ beta
        scale = max(1.4826 * np.median(np.abs(residual - np.median(residual))), 1e-8)
        weights = np.minimum(1.0, 1.5 * scale / np.maximum(np.abs(residual), 1e-8))
        beta = np.linalg.lstsq(matrix * np.sqrt(weights[:, None]),
                               values * np.sqrt(weights), rcond=None)[0]
    return beta


def _score(residual):
    return {
        "median_abs": float(np.median(np.abs(residual))),
        "p90_abs": float(np.percentile(np.abs(residual), 90)),
        "median": float(np.median(residual)),
    }


def _fit_corrections(reference, candidate, tile=32):
    sample = _tile_samples(candidate - reference, tile)
    xy, observed, train = sample[:, :2], sample[:, 2], sample[:, 3].astype(bool)
    if train.sum() < 10 or (~train).sum() < 10:
        raise ValueError("背景 fit/holdout tiles 不足。")
    constant = float(np.median(observed[train]))
    plane = _robust_plane(xy[train], observed[train])
    holdout = ~train
    predict_plane = plane[0] + xy[:, 0] * plane[1] + xy[:, 1] * plane[2]
    report = {
        "train_tiles": int(train.sum()), "heldout_tiles": int(holdout.sum()),
        "constant_MJy_per_sr": constant,
        "plane_MJy_per_sr_coefficients": [float(v) for v in plane],
        "heldout_constant": _score(observed[holdout] - constant),
        "heldout_plane": _score(observed[holdout] - predict_plane[holdout]),
    }
    height, width = reference.shape
    y, x = np.mgrid[:height, :width]
    x = 2 * (x + 0.5) / width - 1
    y = 2 * (y + 0.5) / height - 1
    surface = plane[0] + plane[1] * x + plane[2] * y
    corrected = {"constant": candidate - constant, "plane": candidate - surface}
    return corrected, report


def _half_mean(images, numbers):
    stack = np.stack([images[i] for i in numbers])
    count = np.isfinite(stack).sum(axis=0)
    return np.where(count > 0, np.nansum(stack, axis=0) / np.maximum(count, 1),
                    np.nan).astype(np.float32)


def _heldout_mask(shape, tile=32):
    y, x = np.indices(shape)
    return ((x // tile + y // tile) % 2 == 1)


def run(target=TARGET, observation="jw05114010002", center=(7500, 9500),
        size=512, output="11_Background_CV_roi", tile=32):
    base = Path(config.ROOT_DIR) / target
    destination = Path(output)
    if not destination.is_absolute():
        destination = base / destination
    if destination.exists():
        raise FileExistsError(f"拒絕覆寫既有結果：{destination}")
    if size < 4 * tile or size % tile:
        raise ValueError("size 必須能整除 tile，且至少包含 4×4 tiles。")
    cx, cy = center
    half = size // 2
    source = base / "F212N" / "04_stage3" / "Proposal 5114_F212N_final_i2d.fits"
    header = fits.getheader(source)
    if not (half <= cx < header["NAXIS1"] - half and half <= cy < header["NAXIS2"] - half):
        raise ValueError("ROI 超出 F212N i2d 畫布。")
    roi_wcs = WCS(header).celestial[cy - half:cy + half, cx - half:cx + half]
    original = {}
    for name in FILTERS:
        files = _files_for_filter(base, name, observation)
        original[name] = {}
        for exposure in (1, 2, 3, 4):
            paths = [path for path in files if _exposure_number(path) == exposure]
            original[name][exposure], _, used = _coadd_exposure(paths, roi_wcs, size)
            print(f"{name} exposure {exposure}: {len(used)} slices", flush=True)

    corrections = {method: {} for method in ("constant", "plane")}
    band_reports = {}
    for name, images in original.items():
        band_reports[name] = {}
        for method in corrections:
            corrections[method][name] = {1: images[1]}
        for exposure in (2, 3, 4):
            corrected, report = _fit_corrections(images[1], images[exposure], tile)
            band_reports[name][str(exposure)] = report
            for method in corrections:
                corrections[method][name][exposure] = corrected[method]

    holdout = _heldout_mask((size, size), tile)
    contrast = {}
    line_reports = {}
    for method, bands in corrections.items():
        contrast[method] = {}
        line_reports[method] = {}
        for line, on, off in (("212", "F212N", "F210M"),
                              ("470", "F470N", "F460M")):
            maps = {
                label: _line_contrast(_half_mean(bands[on], exposures),
                                      _half_mean(bands[off], exposures), LEAKAGE[line])
                for label, exposures in (("A", (1, 3)), ("B", (2, 4)))
            }
            contrast[method][line] = maps
            line_reports[method][line] = {
                "all_roi": _repeatability(maps["A"], maps["B"]),
                "heldout_tiles": _repeatability(
                    np.where(holdout, maps["A"], np.nan),
                    np.where(holdout, maps["B"], np.nan)),
            }

    report = {
        "observation": observation, "center_on_F212N_i2d_xy": list(center),
        "size": size, "tile_size": tile, "unit": "MJy/sr",
        "fit": "same-sky per-exposure difference versus exposure 1; alternating tiles fit/holdout",
        "caveat": "relative within-band correction only; exp 1 and cross-filter absolute backgrounds remain unknown",
        "per_filter_fit": band_reports, "line_repeatability": line_reports,
    }
    destination.mkdir(parents=True)
    hdr = roi_wcs.to_header()
    hdr["BUNIT"] = "MJy/sr"
    hdr.add_history("Background A/B trial; not calibrated H2 line flux")
    for method, lines in contrast.items():
        for line, maps in lines.items():
            for label, image in maps.items():
                h = hdr.copy()
                h["BGMODEL"] = method
                h["LINEBAND"] = line
                h["SPLIT"] = label
                fits.writeto(destination / f"{line}_{method}_{label}_signed.fits", image, h)
    _preview(contrast["plane"], destination)
    (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"fits": band_reports, "line": line_reports}, indent=2), flush=True)
    return destination


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", default=TARGET)
    ap.add_argument("--observation", default="jw05114010002")
    ap.add_argument("--center", default="7500,9500", help="F212N final_i2d x,y")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--tile", type=int, default=32)
    ap.add_argument("--output", default="11_Background_CV_roi")
    args = ap.parse_args()
    try:
        center = tuple(int(value) for value in args.center.split(","))
        if len(center) != 2:
            raise ValueError
    except ValueError:
        ap.error("--center 格式必須是 x,y")
    run(args.target, args.observation, center, args.size, args.output, args.tile)


if __name__ == "__main__":
    main()
