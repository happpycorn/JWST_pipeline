"""Controlled N159 colour comparison with the same framing, luminance and V4 stars as E."""

import argparse
import shutil
import tempfile
from pathlib import Path

import cv2 as cv
import n159_palettes as base
import numpy as np

# Input order: 1.15, 3.00, 4.62 micron continuum, and F335M excess.
MIX = {
    "G": (
        [[0.06, 0.1, 0.42, 1.06], [0.21, 0.55, 0.29, 0.13], [0.81, 0.38, 0.015, 0.025]],
        1.57,
        0.38,
    ),
    "H": (
        [[0, 0.16, 0.6, 0.91], [0.18, 0.53, 0.38, 0.04], [0.54, 0.40, 0, 0.1]],
        1.65,
        0.46,
    ),
}
Y = np.float32([0.28, 0.53, 0.19])
# Swatches are labels only. They have no role in computing the image.
SWATCHES = {
    "E": base.PALETTES["E"],
    "G": [(0.21, 0.45, 0.75), (0.29, 0.69, 0.74), (0.95, 0.51, 0.34)],
    "H": [(0.21, 0.48, 0.78), (0.94, 0.68, 0.34), (0.94, 0.36, 0.45)],
}
NAMES = {"E": "原版三色分區", "G": "直接混色", "H": "混色加強玫瑰紅"}


def sky(fields):
    light = base.visible(fields)[0]
    signals = np.maximum(
        (fields - np.float32([4.6, 3.4, 5.5, 1])) / np.float32([12, 15, 34, 40]), 0
    )
    # Only chromaticity uses the low-pass data, to reduce pixel-scale colour noise.
    return light, base.blur(signals, 1.85)


def mix(light, signals, key):
    matrix, exponent, pedestal = MIX[key]
    rgb = cv.transform(signals, np.float32(matrix))
    if key == "H":
        b, m, r, p = signals.transpose(2, 0, 1)
        # A continuous blue contribution at both ends of the shortwave/excess balance.
        rgb[:, :, 2] += 1.18 * (b - p) ** 2 / (0.35 + b + m + r + p)
    rgb += np.float32([0.89, 0.99, 1.17]) * pedestal
    rgb **= exponent
    chroma = rgb / (rgb @ Y)[:, :, None] - 1
    # Roll off chroma smoothly near the sRGB ceiling. Keep the old display brightness.
    ratio = light * np.maximum(chroma.max(axis=2), 0) / (1 - light)
    scale = (1 + ratio**4) ** (-0.25)
    result = np.clip(light[:, :, None] * (1 + chroma * scale[:, :, None]), 0, 1)
    if not np.allclose(result @ Y, light, atol=2e-6, rtol=0):
        raise ValueError("Unexpected brightness change")
    return result


def diagnostic(fields, out):
    """Inspect the central rim before adding stars. Match average RGB deviation from grey."""
    from PIL import Image, ImageDraw, ImageFont

    # 150-bin margins contain all blur kernels used for the display brightness.
    region = fields[1800:3300, 1650:3250]
    light, weights, strength = base.visible(region)
    _, signals = sky(region)
    crop = np.s_[150:-150, 150:-150]
    original = base.display(light, weights, strength, "E")[crop]
    current = mix(light, signals, "H")[crop]
    lum = light[crop][:, :, None]
    valid = lum[:, :, 0] > 0.2

    def deviation(a):
        return np.linalg.norm(a / lum - 1, axis=2)[valid].mean()

    factor = deviation(current) / deviation(original)
    control = lum + (original - lum) * factor
    assert np.isclose(deviation(control), deviation(current))
    print("E chroma multiplier", factor)
    canvas = Image.new("RGB", (1848, 634), "#0c111a")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("/mnt/c/Windows/Fonts/msjhbd.ttc", 23)
    for i, (label, arr) in enumerate(
        [("E　原配色", original), ("E　降低飽和度", control), ("H　重新混色", current)]
    ):
        x = 12 + i * 612
        draw.text((x + 5, 31), label, fill="#ebeff8", font=font, anchor="lm")
        rgb = cv.resize(arr, (600, 554), interpolation=cv.INTER_AREA)
        canvas.paste(Image.fromarray(np.uint8(rgb * 255 + 0.5)), (x, 65))
    canvas.save(
        out / "Nebula_control.jpg", quality=97, subsampling=0, icc_profile=base.icc()
    )


def compare(root, out):
    shutil.copyfile(root / "20_N159_color/N159_E.jpg", out / "N159_E.jpg")
    base.sheets(out, SWATCHES, NAMES)
    base.browser(out, SWATCHES, NAMES)


def render(root, t, out):
    cv.setNumThreads(6)
    out.mkdir(parents=True, exist_ok=True)
    base.prints(t, out, sky_fn=sky, mix_fn=mix, keys=MIX)
    compare(root, out)
    region = cv.warpAffine(
        np.load(t / "fields.npy", mmap_mode="r"),
        base.transform(2),
        (base.CW // 2, base.CH // 2),
        flags=cv.INTER_LINEAR,
    )
    diagnostic(region, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(6)
    with tempfile.TemporaryDirectory(prefix="n159_direct_", dir=Path.home()) as work:
        cache = Path(work)
        base.prepare(args.root, cache)
        base.star_cache(cache)
        render(args.root, cache, args.out or args.root / "21_N159_color")
