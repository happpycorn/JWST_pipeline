"""Independent odd/even-exposure line-contrast check on a small N159 field.

Uses calibrated, tweakreg-aligned *individual* SCI/DQ slices, not the final
coadd or StarNet result. No sky matching, clipping to positive contrast, or
background subtraction is applied. The two halves are independent exposures
from the same detector/visit; a shared systematic can therefore survive in
both. These outputs are diagnostics, not calibrated H2 line maps.
"""

import argparse
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import FITSFixedWarning, WCS
from reproject import reproject_interp
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from scripts.run_n159_constrained_nmf import (
    H2_212_LEAK_IN_F210M, H2_470_LEAK_IN_F460M,
)


TARGET = "Proposal 5114"
FILTERS = {
    "F210M": ("F210M", "02105", "nrca4"),
    "F212N": ("F212N", "02101", "nrca4"),
    "F460M": ("F460M", "02103", "nrcalong"),
    "F470N": ("F444W;F470N", "02101", "nrcalong"),
}
LEAKAGE = {"212": H2_212_LEAK_IN_F210M, "470": H2_470_LEAK_IN_F460M}


def _exposure_number(path):
    match = re.search(r"_(\d{5})_nrc[a-z0-9]+_amp\d+_tweakreg\.fits$", path.name)
    if match is None:
        raise ValueError(f"無法讀取曝光序號：{path.name}")
    return int(match.group(1))


def _files_for_filter(base, filter_name, observation):
    folder, activity, detector = FILTERS[filter_name]
    pattern = f"{observation}_{activity}_?????_{detector}_amp*_tweakreg.fits"
    files = sorted((base / folder / "04_stage3").glob(pattern))
    if not files:
        raise FileNotFoundError(f"沒有找到 {folder}/{pattern}")
    found = {_exposure_number(path) for path in files}
    if not {1, 2, 3, 4}.issubset(found):
        raise ValueError(f"{filter_name} 缺少 1–4 曝光：{sorted(found)}")
    return [path for path in files if _exposure_number(path) in (1, 2, 3, 4)]


def _roi_intersects(input_wcs, input_shape, roi_wcs, size):
    xy = np.array([(0, 0), (size / 2, 0), (size - 1, 0),
                   (0, size / 2), (size / 2, size / 2), (size - 1, size / 2),
                   (0, size - 1), (size / 2, size - 1), (size - 1, size - 1)])
    ra, dec = roi_wcs.pixel_to_world_values(xy[:, 0], xy[:, 1])
    x, y = input_wcs.world_to_pixel_values(ra, dec)
    good = np.isfinite(x) & np.isfinite(y)
    if not good.any():
        return False
    return (x[good].min() < input_shape[1] and x[good].max() >= 0 and
            y[good].min() < input_shape[0] and y[good].max() >= 0)


def _coadd_exposure(paths, roi_wcs, size):
    total = np.zeros((size, size), dtype=np.float64)
    count = np.zeros((size, size), dtype=np.uint16)
    used = []
    for path in paths:
        with fits.open(path, memmap=False) as hdus:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FITSFixedWarning)
                input_wcs = WCS(hdus["SCI"].header).celestial
            if not _roi_intersects(input_wcs, hdus["SCI"].shape, roi_wcs, size):
                continue
            data = np.asarray(hdus["SCI"].data, dtype=np.float32).copy()
            dq = hdus["DQ"].data
            data[(dq & 1) != 0] = np.nan
            data[~np.isfinite(data)] = np.nan
            projected, _ = reproject_interp(
                (data, input_wcs), roi_wcs, shape_out=(size, size), order="bilinear"
            )
            good = np.isfinite(projected)
            total[good] += projected[good]
            count[good] += 1
            used.append(path.name)
    result = np.full((size, size), np.nan, dtype=np.float32)
    np.divide(total, count, out=result, where=count > 0)
    return result, count, used


def _match_scalar_offsets(single):
    """Align exposure DC levels within one filter, keeping exp 1 as reference."""
    common = np.all(np.isfinite([single[i] for i in (1, 2, 3, 4)]), axis=0)
    if common.sum() < 100:
        raise ValueError("四次曝光共同重疊不足，不能估計 scalar offsets。")
    offsets = {i: float(np.median((single[i] - single[1])[common]))
               for i in (1, 2, 3, 4)}
    return {i: single[i] - offsets[i] for i in (1, 2, 3, 4)}, offsets


def _half_coadds(files, roi_wcs, size, match_offsets=False):
    by_exposure = {i: [] for i in (1, 2, 3, 4)}
    for path in files:
        by_exposure[_exposure_number(path)].append(path)
    single = {}
    used = {}
    for exposure, paths in by_exposure.items():
        single[exposure], _, used[exposure] = _coadd_exposure(paths, roi_wcs, size)
        print(f"  exposure {exposure}: {len(used[exposure])} amplifier slices", flush=True)
    offsets = None
    if match_offsets:
        single, offsets = _match_scalar_offsets(single)
    halves = {}
    counts = {}
    for label, numbers in (("A", (1, 3)), ("B", (2, 4))):
        stack = np.stack([single[i] for i in numbers])
        counts[label] = np.isfinite(stack).sum(axis=0).astype(np.uint8)
        halves[label] = np.where(
            counts[label] > 0,
            np.nansum(stack, axis=0) / np.maximum(counts[label], 1), np.nan
        ).astype(np.float32)
    return halves, counts, used, offsets


def _line_contrast(on, off, leakage):
    return ((on - off) / (1.0 - leakage)).astype(np.float32)


def _corr(a, b, mask):
    if mask.sum() < 100:
        return None
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


def _highpass(image, valid, sigma):
    clean = np.where(valid, image, 0.0)
    smooth = gaussian_filter(clean, sigma) / np.maximum(
        gaussian_filter(valid.astype(float), sigma), 1e-8
    )
    return np.where(valid, image - smooth, np.nan)


def _smooth_valid(image, valid, sigma):
    weight = gaussian_filter(valid.astype(float), sigma)
    value = gaussian_filter(np.where(valid, image, 0.0), sigma)
    return np.where(valid, value / np.maximum(weight, 1e-8), np.nan)


def _repeatability(a, b):
    valid = np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 100:
        raise ValueError("A/B 共同覆蓋不足，無法檢驗。")
    difference = a - b
    smooth_a = _smooth_valid(a, valid, sigma=4)
    smooth_b = _smooth_valid(b, valid, sigma=4)
    high_a = _highpass(smooth_a, valid, sigma=20)
    high_b = _highpass(smooth_b, valid, sigma=20)
    return {
        "common_pixels": int(valid.sum()),
        "common_fraction_of_roi": float(valid.mean()),
        "raw_correlation": _corr(a, b, valid),
        "smoothed_4px_correlation": _corr(smooth_a, smooth_b, valid),
        "smoothed_4px_highpass_correlation": _corr(high_a, high_b, valid),
        "median_A": float(np.median(a[valid])),
        "median_B": float(np.median(b[valid])),
        "A_minus_B_median": float(np.median(difference[valid])),
        "A_minus_B_mad": float(1.4826 * np.median(np.abs(difference[valid] - np.median(difference[valid])))),
        "warning": "highpass correlation is only a morphology diagnostic; shared systematic patterns can correlate",
    }


def _preview(contrasts, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(15, 8), constrained_layout=True)
    for row, (line, data) in enumerate(contrasts.items()):
        a, b = data["A"], data["B"]
        common = np.isfinite(a) & np.isfinite(b)
        smooth_a = _smooth_valid(a, common, sigma=4)
        smooth_b = _smooth_valid(b, common, sigma=4)
        panels = [smooth_a, smooth_b, smooth_a - smooth_b,
                  _highpass(smooth_a, common, sigma=20)]
        titles = ["A odd, smoothed", "B even, smoothed", "A − B, smoothed",
                  "A high-pass diagnostic"]
        common_limit = np.nanpercentile(np.abs(np.stack((smooth_a, smooth_b))), 97)
        for col, (panel, title) in enumerate(zip(panels, titles)):
            ax = axes[row, col]
            limit = common_limit if col < 2 else np.nanpercentile(np.abs(panel), 97)
            ax.imshow(panel, origin="lower", cmap="coolwarm", vmin=-limit, vmax=limit)
            ax.set_title(f"{line}: {title}")
            ax.axis("off")
    fig.savefig(output / "split_half_preview.png", dpi=125)
    plt.close(fig)


def run(target=TARGET, observation="jw05114010002", center=(7500, 9500),
        size=512, output="10_LineContrast_split_half_roi", match_offsets=False):
    base = Path(config.ROOT_DIR) / target
    destination = Path(output)
    if not destination.is_absolute():
        destination = base / destination
    if destination.exists():
        raise FileExistsError(f"拒絕覆寫既有結果：{destination}")
    if size < 64 or size % 2:
        raise ValueError("ROI size 必須為至少 64 的偶數。")
    cx, cy = center
    half = size // 2
    source = base / "F212N" / "04_stage3" / "Proposal 5114_F212N_final_i2d.fits"
    source_header = fits.getheader(source)
    if not (half <= cx < source_header["NAXIS1"] - half and
            half <= cy < source_header["NAXIS2"] - half):
        raise ValueError("ROI 超出 F212N mosaic。")
    roi_wcs = WCS(source_header).celestial[cy - half:cy + half, cx - half:cx + half]
    files = {name: _files_for_filter(base, name, observation) for name in FILTERS}
    coadds = {}
    counts = {}
    used = {}
    offsets = {}
    for name, paths in files.items():
        print(f"{name}: {len(paths)} candidate amplifier slices", flush=True)
        coadds[name], counts[name], used[name], offsets[name] = _half_coadds(
            paths, roi_wcs, size, match_offsets=match_offsets
        )
    contrasts = {}
    for line, on_name, off_name in (("212", "F212N", "F210M"),
                                    ("470", "F470N", "F460M")):
        contrasts[line] = {
            label: _line_contrast(coadds[on_name][label], coadds[off_name][label], LEAKAGE[line])
            for label in ("A", "B")
        }
    report = {
        "observation": observation, "center_on_F212N_i2d_xy": list(center),
        "size": size, "unit": "MJy/sr", "split": {"A": [1, 3], "B": [2, 4]},
        "processing": "individual tweakreg SCI; DQ bit 1 masked; flat F_nu; line overlap corrected",
        "scalar_offset_matching": match_offsets,
        "per_exposure_offsets_relative_to_exp1": offsets,
        "caveat": ("same detector and visit in both halves; correlated systematics remain possible; "
                   "scalar matching fixes one filter's exposure DC levels only, and does not preserve "
                   "an absolute cross-filter line zero point"),
        "used_slices": used,
        "per_filter": {name: _repeatability(data["A"], data["B"])
                       for name, data in coadds.items()},
        "line_212": _repeatability(contrasts["212"]["A"], contrasts["212"]["B"]),
        "line_470": _repeatability(contrasts["470"]["A"], contrasts["470"]["B"]),
    }
    destination.mkdir(parents=True)
    hdr = roi_wcs.to_header()
    hdr["BUNIT"] = "MJy/sr"
    hdr.add_history("Odd/even exposure contrast; not calibrated H2 line flux")
    hdr.add_history("Per-exposure scalar DC matching applied" if match_offsets
                    else "No per-exposure sky/background matching applied")
    for line, data in contrasts.items():
        for label, image in data.items():
            h = hdr.copy()
            h["LINEBAND"] = line
            h["SPLIT"] = label
            fits.writeto(destination / f"{line}_{label}_signed.fits", image, h)
        h = hdr.copy()
        h["LINEBAND"] = line
        h["SPLIT"] = "A-B"
        fits.writeto(destination / f"{line}_A_minus_B.fits", data["A"] - data["B"], h)
    for name, data in coadds.items():
        for label, image in data.items():
            h = hdr.copy()
            h["FILTER"] = name
            h["SPLIT"] = label
            fits.writeto(destination / f"{name}_{label}_coadd.fits", image, h)
    _preview(contrasts, destination)
    (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("line_212", "line_470")}, indent=2), flush=True)
    return destination


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", default=TARGET)
    ap.add_argument("--observation", default="jw05114010002")
    ap.add_argument("--center", default="7500,9500", help="F212N final_i2d x,y")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--output", default="10_LineContrast_split_half_roi")
    ap.add_argument("--match-offsets", action="store_true",
                    help="另做各波段曝光零點 scalar matching；不保留跨波段絕對零點")
    args = ap.parse_args()
    try:
        center = tuple(int(v) for v in args.center.split(","))
        if len(center) != 2:
            raise ValueError
    except ValueError:
        ap.error("--center 格式必須是 x,y")
    run(args.target, args.observation, center, args.size, args.output, args.match_offsets)


if __name__ == "__main__":
    main()
