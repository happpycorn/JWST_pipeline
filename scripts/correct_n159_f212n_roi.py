"""Conservative, reversible F212N relative-background correction on one ROI.

Only the four exposures of one observation are compared at identical sky
coordinates. Exposure 1 defines an arbitrary within-filter zero point. A plane
is accepted over a constant only when held-out tiles improve substantially;
neither model establishes an absolute sky or an H2 line flux. Original FITS and
the Stage 3 mosaic are never modified.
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
from scripts.diagnose_n159_background_cv import (
    _fit_corrections, _half_mean, _heldout_mask,
)
from scripts.diagnose_n159_split_half import (
    _coadd_exposure, _exposure_number, _files_for_filter, _repeatability,
)


def _select_model(report, minimum_fraction=0.10, maximum_p90_increase=0.02):
    """Require a material held-out gain without worsening the error tail."""
    constant = report["heldout_constant"]
    plane = report["heldout_plane"]
    if (constant["median_abs"] > 0 and
            plane["median_abs"] <= (1 - minimum_fraction) * constant["median_abs"] and
            plane["p90_abs"] <= (1 + maximum_p90_increase) * constant["p90_abs"]):
        return "plane"
    return "constant"


def _halves(images):
    return {"A": _half_mean(images, (1, 3)),
            "B": _half_mean(images, (2, 4))}


def _heldout_repeatability(halves, mask):
    return _repeatability(np.where(mask, halves["A"], np.nan),
                          np.where(mask, halves["B"], np.nan))


def run(target="Proposal 5114", observation="jw05114010002",
        center=(7500, 9500), size=512, tile=32,
        output="12_F212N_relative_bg_roi"):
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
    if not (half <= cx < header["NAXIS1"] - half and
            half <= cy < header["NAXIS2"] - half):
        raise ValueError("ROI 超出 F212N i2d 畫布。")
    roi_wcs = WCS(header).celestial[cy - half:cy + half, cx - half:cx + half]
    files = _files_for_filter(base, "F212N", observation)
    original = {}
    used = {}
    for exposure in (1, 2, 3, 4):
        paths = [p for p in files if _exposure_number(p) == exposure]
        original[exposure], _, used[exposure] = _coadd_exposure(paths, roi_wcs, size)
        print(f"F212N exposure {exposure}: {len(used[exposure])} slices", flush=True)
        if not used[exposure]:
            raise ValueError(f"曝光 {exposure} 不覆蓋 ROI。")

    corrected = {1: original[1]}
    decisions = {}
    for exposure in (2, 3, 4):
        candidates, cv = _fit_corrections(original[1], original[exposure], tile)
        method = _select_model(cv)
        corrected[exposure] = candidates[method].astype(np.float32)
        decisions[str(exposure)] = {"selected": method, "cross_validation": cv}

    heldout = _heldout_mask((size, size), tile)
    raw_halves = _halves(original)
    fixed_halves = _halves(corrected)
    report = {
        "filter": "F212N", "observation": observation,
        "center_on_F212N_i2d_xy": list(center), "size": size,
        "tile_size": tile, "unit": "MJy/sr", "reference_exposure": 1,
        "model_selection": "plane only if held-out tile median absolute error improves >=10% and p90 grows <=2%",
        "decisions": decisions, "used_slices": used,
        "repeatability": {
            "raw": _heldout_repeatability(raw_halves, heldout),
            "corrected": _heldout_repeatability(fixed_halves, heldout),
        },
        "limitations": (
            "Within-F212N relative correction only; exposure 1 is uncorrected, "
            "cross-filter absolute sky is unknown. This one-ROI result must not "
            "be extrapolated to the full mosaic or interpreted as H2 flux."
        ),
    }
    raw_score = report["repeatability"]["raw"]
    fixed_score = report["repeatability"]["corrected"]
    report["assessment"] = {
        "relative_zero_point_improved": (
            abs(fixed_score["A_minus_B_median"]) <
            abs(raw_score["A_minus_B_median"])
        ),
        "spatial_repeatability_improved": (
            fixed_score["smoothed_4px_correlation"] >=
            raw_score["smoothed_4px_correlation"] and
            fixed_score["A_minus_B_mad"] <= raw_score["A_minus_B_mad"]
        ),
        "adopt_for_stage3_or_h2_map": False,
        "reason": "Relative DC alignment alone cannot validate spatial structure or the cross-filter line zero point.",
    }
    destination.mkdir(parents=True)
    hdr = roi_wcs.to_header()
    hdr["BUNIT"] = "MJy/sr"
    hdr.add_history("F212N within-band relative-background ROI test")
    hdr.add_history("Exposure 1 is the arbitrary reference; not H2 line flux")
    for label, image in fixed_halves.items():
        fits.writeto(destination / f"F212N_corrected_{label}.fits", image, hdr)
    fits.writeto(destination / "F212N_corrected_mean.fits",
                 _half_mean(corrected, (1, 2, 3, 4)), hdr)
    fits.writeto(destination / "F212N_corrected_A_minus_B.fits",
                 fixed_halves["A"] - fixed_halves["B"], hdr)
    (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"decisions": decisions,
                      "repeatability": report["repeatability"]}, indent=2), flush=True)
    return destination


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", default="Proposal 5114")
    ap.add_argument("--observation", default="jw05114010002")
    ap.add_argument("--center", default="7500,9500", help="F212N final_i2d x,y")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--tile", type=int, default=32)
    ap.add_argument("--output", default="12_F212N_relative_bg_roi")
    args = ap.parse_args()
    try:
        center = tuple(int(value) for value in args.center.split(","))
        if len(center) != 2:
            raise ValueError
    except ValueError:
        ap.error("--center 格式必須是 x,y")
    run(args.target, args.observation, center, args.size, args.tile, args.output)


if __name__ == "__main__":
    main()
