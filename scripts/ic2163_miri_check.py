"""Diagnose the local IC 2163 row subtraction using matched sky apertures."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image, ImageDraw, ImageFont

BANDS = ("F770W", "F1130W", "F1500W")
# Zero-based pixels in the local v1 F770W image.
POINTS = {
    "A": (2070, 2390),
    "B": (1464, 2103),
    "sky1": (1900, 2560),
    "sky2": (2200, 2490),
    "sky3": (1350, 2260),
}

# Folder names on disk. The mosaics inside keep the pipeline target name.
FOLDERS = {"v1": "01_miri_local_v1", "v2": "02_miri_local_v2"}


def source(root, b, v):
    if v == "official":
        return (
            root
            / "00_MAST/JWST_6553_I2D"
            / f"jw06553-o001_t001_miri_{b.lower()}_i2d.fits"
        )
    return (
        root
        / FOLDERS[v]
        / b
        / "04_stage3"
        / f"MIRI_local_{v}_{b}_final_i2d.fits"
    )


def sample(path, world):
    with fits.open(path) as h:
        image = h["SCI"] if "SCI" in h else h[0]
        a = image.data.astype("f4")
        if "WHT" in h:
            a[h["WHT"].data <= 0] = np.nan
        x, y = WCS(image.header).world_to_pixel_values(*world)
        return cv2.remap(
            a,
            x.astype("f4"),
            y.astype("f4"),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=float("nan"),
        )


def check_detector(root, b):
    """Check native pixels before Stage 3 and count the switch in all RATE headers."""
    out = {}
    exp = {}
    for v in ("v1", "v2"):
        folder = root / FOLDERS[v] / b
        rates = sorted((folder / "02_stage1").glob("*_rate.fits"))
        assert len(rates) == 48
        out[v + "_destripe"] = sum(
            bool(fits.getheader(p).get("DESTRIPE", False)) for p in rates
        )
        name = next(
            p.name.removesuffix("rate.fits")
            for p in rates
            if p.name.startswith("jw06553001002_") and "_00001_" in p.name
        )
        if "exposure" in out:
            assert out["exposure"] == name
        out["exposure"] = name
        for stage, directory in [("rate", "02_stage1"), ("cal", "03_stage2")]:
            with fits.open(folder / directory / (name + stage + ".fits")) as h:
                assert h[0].header["FILTER"] == b
                exp[v, stage] = h["SCI"].data.astype(float)
                if stage == "cal":
                    exp[v, "dq"] = h["DQ"].data.copy()
                    out[v + "_crds"] = h[0].header["CRDS_CTX"]
    row = exp["v2", "rate"] - exp["v1", "rate"]
    valid = np.isfinite(row).sum(1) > 300
    out["row_scatter_dn_s"] = float(np.median(np.nanstd(row[valid], axis=1)))
    diff = exp["v2", "cal"] - exp["v1", "cal"]
    use = np.isfinite(diff) & (exp["v1", "dq"] == 0) & (exp["v2", "dq"] == 0)
    box = np.s_[126:161, 838:873]
    out["cal_patch_n"] = int(use[box].sum())
    out["cal_delta_mjy_sr"] = float(np.median(diff[box][use[box]]))
    return out


def smooth(a):
    """Preview only. Quantitative checks use the unsmoothed common samples."""

    def blur(x):
        return cv2.GaussianBlur(x, (0, 0), 4)

    weight = blur(np.isfinite(a).astype("f4"))
    return np.where(
        weight > 0.5, blur(np.nan_to_num(a)) / np.maximum(weight, 0.001), np.nan
    )


def run(root, dest):
    cv2.setNumThreads(2)
    dest.mkdir()
    ref = WCS(fits.getheader(source(root, "F770W", "v1")))
    y, x = np.mgrid[1750:2650, 1050:2450]
    world = ref.pixel_to_world_values(x, y)
    results = {
        "ref": "v1 F770W, origin 0",
        "radius_px": 22,
        "points": POINTS,
        "radec_deg": {
            k: [float(a) for a in ref.pixel_to_world_values(*p)]
            for k, p in POINTS.items()
        },
    }
    board = Image.new("RGB", (1516, 1112), "#0c1018")
    draw = ImageDraw.Draw(board)

    def write(x, y, s, size=21, color="#d6dfef"):
        draw.text(
            (x, y),
            s,
            color,
            font=ImageFont.truetype("/mnt/c/Windows/Fonts/msjhbd.ttc", size),
            anchor="lt",
        )

    for i, title in enumerate(
        ["V1   /   舊版", "V2   /   重跑", "MAST   /   官方 I2D"]
    ):
        write(14 + i * 500, 12, title, 24)
    for j, b in enumerate(BANDS):
        result = {"detector": check_detector(root, b)}
        samples = [sample(source(root, b, v), world) for v in ("v1", "v2", "official")]
        common = np.isfinite(samples).all(0)
        masks = {
            k: common & ((x - u) ** 2 + (y - v) ** 2 < 22**2)
            for k, (u, v) in POINTS.items()
        }
        result["samples"] = {k: int(m.sum()) for k, m in masks.items()}
        for i, (v, z) in enumerate(zip(("v1", "v2", "official"), samples, strict=True)):
            med = {k: float(np.median(z[m])) for k, m in masks.items()}
            diff = z - samples[-1]
            shift = float(np.median(diff[common]))
            residual = {k: float(np.median(diff[m])) for k, m in masks.items()}
            sky = float(np.median([residual[k] for k in ("sky1", "sky2", "sky3")]))
            result[v] = {
                "median_mjy_sr": med,
                "display_shift": shift,
                "control_delta": sky,
                "residual_mjy_sr": {k: residual[k] - sky for k in ("A", "B")},
            }
            # Common stretch per row after a scalar zero-point match, no local fits.
            base = np.percentile(samples[-1][common], 8)
            scale = (0.53, 1.05, 1.0)[j]
            display = 0.28 + 0.23 * np.arcsinh(
                (smooth(np.where(common, z, np.nan)) - shift - base) / scale
            )
            thumb = cv2.resize(
                np.nan_to_num(display), (490, 315), interpolation=cv2.INTER_AREA
            )
            tile = Image.fromarray(np.uint8(np.clip(thumb * 255, 0, 255)))
            left, top = 14 + i * 500, 53 + j * 334
            board.paste(tile, (left, top))
            draw.rectangle((left, top, left + 108, top + 32), fill="#0c1018")
            write(left + 6, top + 5, b, 19)
            for key in ("A", "B"):
                u, t = POINTS[key]
                cx = left + round((u - 1050) * 0.35)
                cy = top + round((t - 1750) * 0.35)
                draw.ellipse(
                    (cx - 17, cy - 17, cx + 17, cy + 17), outline="#ffb74b", width=2
                )
                write(cx + 15, cy + 16, key, 17, "#ffbe5b")
        results[b] = result
        print(
            b,
            result["detector"],
            result["v1"]["residual_mjy_sr"],
            result["v2"]["residual_mjy_sr"],
            flush=True,
        )
    write(
        16,
        1064,
        "同列使用相同天區與拉伸，僅平移整體亮度。圈出兩處凹陷，數值以未平滑影像量測。",
        20,
    )
    board.save(dest / "comparison.png")
    (dest / "measurements.json").write_text(
        json.dumps(results, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
