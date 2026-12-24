"""Recolor HR A at constant linear-light Y, then test a separate contrast pass."""

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from PIL import Image, ImageDraw, ImageFont

from scripts.ic2163_palette import Y, blend, board, native_rgb, palette, ramp, repeat

STOPS = "548aff 79afff a8d3ff eff6ff ffe9b9 ffab55 f44928"
LABELS = {
    "F": "原始淡藍與琥珀",
    "F1": "只平滑色彩",
    "F2": "平滑後拉開冷暖",
    "AF": "A 的層次與 F 的色彩",
    "A": "原始黑體色",
    "A1": "原色加濃",
    "A2": "藍白、淡金與橙紅",
    "A3": "A2 加強塵帶與旋臂對比",
}
REGIONS = {
    "IC2163": (1200, 1030, 2020, 1650),
    "bridge": (2010, 950, 2850, 1420),
    "NGC2207": (2860, 675, 3660, 1350),
}


def decode(a):
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def encode(a):
    return np.where(
        a <= 0.0031308, a * 12.92, 1.055 * np.maximum(a, 0) ** (1 / 2.4) - 0.055
    )


def relight(rgb, y):
    """Preserve linear RGB ratios until the requested display Y approaches gamut limits."""
    lin = decode(rgb)
    lum = lin @ Y
    delta = (
        np.divide(
            lin, lum[..., None], out=np.ones_like(lin), where=lum[..., None] > 1e-10
        )
        - 1
    )
    radius = np.maximum(-delta.min(2), delta.max(2) * y / np.maximum(1 - y, 1e-7))
    knee = 0.87
    soft = knee + (1 - knee) * np.tanh((radius - knee) / (1 - knee))
    scale = np.where(radius <= knee, 1, soft / np.maximum(radius, 1e-6))
    return encode(np.clip(y[..., None] * (1 + delta * scale[..., None]), 0, 1))


def enhance(level, valid):
    """Bound the contrast pass to intermediate scales and taper at black and white."""
    # Compute only a low-frequency adjustment on the analysis grid.
    size = (level.shape[1] // 3, level.shape[0] // 3)

    def down(a):
        return cv2.resize(a.astype("f4"), size, interpolation=cv2.INTER_AREA)

    weight = down(valid)
    data = down(np.where(valid, level, 0))

    def blur(sigma):
        def gaussian(a):
            return cv2.GaussianBlur(a, (0, 0), sigma)

        return gaussian(data) / np.maximum(gaussian(weight), 1e-7)

    a, b, c, d = [blur(s) for s in (1, 4, 13, 25)]
    # Faint areas and the outer edges are excluded from local enhancement.
    mid = 0.36 * (a - b) + 0.46 * (b - c) + 0.27 * (c - d)
    boost = 0.05 * np.tanh(mid / 0.05) * np.clip((c - 0.055) / 0.17, 0, 1)
    boost *= np.clip((cv2.GaussianBlur(weight, (0, 0), 13) - 0.7) / 0.29, 0, 1)
    delta = cv2.resize(boost, level.shape[::-1])
    fade = np.minimum(1, level / 0.22) * np.minimum(1, (1 - level) / 0.2)
    return np.where(valid, level + fade * delta, 0)


def metrics(rgb, mask, level):
    use = mask & (level > 0.15) & (level < 0.84)

    def spread(p):
        diff = cv2.GaussianBlur(p, (0, 0), 5) - cv2.GaussianBlur(p, (0, 0), 32)
        return float(np.sqrt(np.mean(diff[ok] ** 2)))

    stats = {
        "median_channel_range": float(np.median((rgb.max(2) - rgb.min(2))[use])),
        "channel_at_ceiling": float(np.mean(rgb.max(2)[use] >= 0.99998)),
    }
    for name, (l, t, r, b) in REGIONS.items():
        z = rgb[t:b, l:r]
        ok = use[t:b, l:r]
        gray = encode(decode(z) @ Y)
        stats[name] = {
            "light_rms": spread(gray),
            "color_rms": spread(z - gray[..., None]),
        }
    return stats


def smooth_color(z, weight, sigma):
    def g(x):
        return cv2.GaussianBlur(x, (0, 0), sigma)

    return g(z * weight) / np.maximum(g(weight), 1e-7)


def f_coordinates(maps, valid, params, code):
    """Smooth the continuous ramp position, never select on output hue."""
    u, v, r, sat = maps.transpose(2, 0, 1)
    _, _, (a, b, c, d) = params["ramps"][5]
    cfg = params["settings"]
    ir = (cfg["gain"] * r) ** cfg["exponent"]
    w = ir / np.maximum((1 - r) ** cfg["exponent"] + ir, 1e-7)
    t = (a + (b - a) * u**1.48) * (1 - w) + (c + (d - c) * v) * w
    if code != "F":
        weight = valid * np.minimum(1, 2 * sat)
        t = (
            0.10 * t
            + 0.60 * smooth_color(t, weight, 4.5)
            + 0.30 * smooth_color(t, weight, 10)
        )
        sat = 0.25 * sat + 0.75 * smooth_color(sat, weight, 4.5)
        boost = 1.0 if code == "F1" else 1.075
        if code in ("F2", "AF"):
            sat *= 1.15
        t = np.clip(0.5 + boost * (t - 0.5), 0, 1)
    return t, sat


def f_color(maps, valid, params, code):
    t, sat = f_coordinates(maps, valid, params, code)
    colors = params["ramps"][5][1]
    col = 1 + (ramp(t, palette(colors)) - 1) * sat[..., None]
    return np.where(valid[..., None], col, 0)


def orange_diagnostic(im, repair, dest, code):
    # Color thresholds below are used only on the already rendered preview.
    z = np.asarray(im).astype("f4") / 255
    hue, sat, val = cv2.cvtColor(z, cv2.COLOR_RGB2HSV).transpose(2, 0, 1)
    orange = (hue >= 15) & (hue < 38) & (sat > 0.24) & (val > 0.15)
    n, _, stats, _ = cv2.connectedComponentsWithStats(orange.astype("u1"))
    bridge = np.s_[312:475, 670:950]
    if code == "F":
        loc = np.asarray(im).copy()
        loc[orange] = [255, 126, 16]
        loc[cv2.dilate(repair.astype("u1"), np.ones((5, 5), "u1")) > 0] = [24, 240, 229]
        cv2.rectangle(loc, (670, 312), (949, 474), (240, 240, 240), 1)
        Image.fromarray(loc).save(dest / "orange_check.png")
    return {
        "orange": int(orange.sum()),
        "repair_overlap": int((orange & repair).sum()),
        "bridge_orange": int(orange[bridge].sum()),
        "bridge_repair": int(repair[bridge].sum()),
        "pieces": n - 1,
        "pieces_below_20px": int((stats[1:, 4] < 20).sum()),
    }


def comparison(ims, dest):
    tiles = [(k + "    " + LABELS[k], [], im) for k, im in ims.items()]
    board(
        tiles,
        2,
        786,
        f"IC 2163 + NGC 2207     /     赫羅圖 {next(iter(ims))}     ·     同一視野與顯示尺度",
        dest / "compare.png",
    )
    sheet = Image.new("RGB", (1548, 1074), "#0a101b")
    paint = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("/mnt/c/Windows/Fonts/msjhbd.ttc", 20)
    for col, (k, im) in enumerate(ims.items()):
        x = 14 + 383 * col
        paint.text((x, 12), k + "    " + LABELS[k], fill="#cbe5ff", font=font)
        for row, (cx, cy) in enumerate([(1620, 1330), (2395, 1185), (3215, 970)]):
            roi = im.crop((cx - 369, cy - 330, cx + 369, cy + 330))
            sheet.paste(
                roi.resize((369, 330), Image.Resampling.LANCZOS), (x, 48 + 340 * row)
            )
    sheet.save(dest / "structure.png")


def run(src, dest, *, f_trial=False):
    cv2.setNumThreads(2)
    dest.mkdir()
    hashes = {
        name: dig
        for dig, name in (
            s.split(maxsplit=1) for s in (src / "SHA256SUMS").read_text().splitlines()
        )
    }
    results = {
        "inputs": {},
        "stops": "HR F" if f_trial else STOPS,
        "regions": REGIONS,
        "metrics": {},
    }
    for key in [
        "mix.json",
        "A_5040.tif",
        "F_5040.tif" if f_trial else "D_5040.tif",
        "color_maps.fits",
        "luminance.fits",
    ]:
        with (src / key).open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != hashes[key]:
            raise ValueError(key)
        results["inputs"][key] = actual
    params = json.loads((src / "mix.json").read_text())
    assert params["hr"]
    _, stops, limits = params["ramps"][0]
    with fits.open(src / "color_maps.fits") as h:
        maps = np.nan_to_num(np.stack([k.data for k in h[1:5]], 2))
        observed = h["FOOTPRINT"].data > 0
        valid = observed | (h["REPAIRED"].data > 0)
    with fits.open(src / "luminance.fits") as h:
        light = h[0].data.astype("f4")
        np.testing.assert_equal(np.isfinite(light), repeat(valid))
        np.testing.assert_equal(h["FOOTPRINT"].data, repeat(observed))
    light = np.nan_to_num(light)
    norm = np.maximum(cv2.resize(valid.astype("f4"), light.shape[::-1]), 1e-6)
    use = repeat(observed)
    ims = {}
    codes = ["A", "F", "F1", "F2", "AF"] if f_trial else ["D", "A", "A1", "A2", "A3"]
    for code in codes:
        print(code, flush=True)
        if code in ["A", "D", "F"]:
            packed = cv2.imread(str(src / (code + "_5040.tif")), cv2.IMREAD_UNCHANGED)
            assert packed.dtype == np.uint16
            rgb = packed[:, :, ::-1].astype("f4") / 65535
            np.testing.assert_allclose(rgb @ Y, light, atol=8e-6)
            if code == "A":
                target = decode(rgb) @ Y
                detail = decode(enhance(encode(target), repeat(valid)))
            elif code == "F":
                f_target = decode(rgb) @ Y
        else:
            if f_trial:
                small = f_color(maps, valid, params, code)
                donor = blend(
                    light, cv2.resize(small, light.shape[::-1]) / norm[..., None]
                )
            elif code != "A3":
                settings = params["settings"] | {
                    "saturation": 2.0 if code == "A1" else 1.0
                }
                donor = native_rgb(
                    light,
                    norm,
                    maps,
                    valid,
                    [stops if code == "A1" else STOPS, limits],
                    **settings,
                )
            if f_trial:
                y = detail if code == "AF" else f_target
            else:
                y = detail if code == "A3" else target
            rgb = np.empty_like(donor)
            for start in range(0, len(light), 128):
                sl = slice(start, start + 128)
                rgb[sl] = relight(donor[sl], y[sl])
            packed = np.uint16(rgb[:, :, ::-1] * 65535 + 0.5)
            path = dest / (code + "_5040.tif")
            if not cv2.imwrite(str(path), packed, [cv2.IMWRITE_TIFF_COMPRESSION, 1]):
                raise OSError(path)
            np.testing.assert_equal(cv2.imread(str(path), -1), packed)
            rgb = packed[:, :, ::-1].astype("f4") / 65535
            error = float(np.max(abs(decode(rgb) @ Y - y)))
            assert error < 2e-5 and not np.any(rgb[~repeat(valid)])
            results[code + "_max_y_error"] = error
        results["metrics"][code] = metrics(rgb, use, light)
        if code != codes[0]:
            im = Image.fromarray(np.uint8(packed[:, :, ::-1] >> 8))
            ims[code] = im
            if code != codes[1]:
                im.save(dest / (code + "_5040.png"), compress_level=2)
            preview = im.resize((1680, 740), Image.Resampling.LANCZOS)
            preview.save(dest / (code + ".png"))
            if f_trial:
                results["metrics"][code]["orange_check"] = orange_diagnostic(
                    preview, valid & ~observed, dest, code
                )
    comparison(ims, dest)
    (dest / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    f_trial = sys.argv[1] == "--f"
    run(*map(Path, sys.argv[2 if f_trial else 1 :]), f_trial=f_trial)
