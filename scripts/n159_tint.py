"""Compare two continuous colour transfers on the J nebula with the same V4 stars."""

import argparse
import shutil
import tempfile
from pathlib import Path

import cv2 as cv
import n159_coherence as j
import numpy as np
from PIL import Image, ImageDraw, ImageFont

base = j.base
NAMES = {"J": "原配色", "K": "灰藍", "L": "暖灰與淡金"}
HUES = {
    "J": j.HUES["J"],
    "K": [(0.25, 0.45, 0.70), (0.47, 0.55, 0.64), (0.65, 0.36, 0.36)],
    "L": [(0.25, 0.47, 0.70), (0.77, 0.65, 0.47), (0.65, 0.36, 0.36)],
}
REGIONS = [("左側亮團", 580, 1260), ("中央暗雲", 990, 1440), ("右側亮雲", 1830, 1110)]


def balance(rgb, light, key):
    """Use the same two chroma coordinates and curve at every position."""
    r, g, b = rgb.transpose(2, 0, 1)
    x = r - b
    e = g - 0.5 * (r + b)
    # Slow the transition close to the neutral axis and leave grey exactly grey.
    eps = 0.026 * light
    radius = np.hypot(x, eps) - eps
    u = np.maximum(e - 0.27 * radius, 0)
    amount = u * u / np.hypot(u, eps)
    if key == "K":
        x = x - 1.00 * amount
        limit = 0.115 * np.maximum(x, 0)
    elif key == "L":
        x = x + 1.02 * amount
        limit = 0.126 * np.maximum(x, 0) + 0.044 * np.maximum(-x, 0)
    else:
        raise ValueError(key)
    # Smoothly cap green relative to red and blue. Keep the cool and warm
    # colour differences bounded without a discontinuity at the ceiling.
    width = 0.22 * np.abs(limit)
    delta = e - limit
    e -= 0.5 * (delta + np.hypot(delta, width))
    mid = light - 0.105 * x - 0.43 * e
    out = np.stack([mid + 0.5 * x, mid + e, mid - 0.5 * x], axis=2)
    if out.min() < 0 or out.max() > 1:
        # If a colour would be out of gamut, scale all deviations from grey equally.
        y = light[:, :, None]
        off = out - y
        scale = np.maximum(
            1, np.maximum(off.max(axis=2) / (1 - light), -off.min(axis=2) / light)
        )
        out = np.clip(y + off / scale[:, :, None], 0, 1)
    if not np.allclose(out @ j.Y, light, rtol=0, atol=2e-6):
        raise ValueError("Nebular luminance changed")
    return out


def mix(light, rgb, broad, key):
    nebula = j.mix(light, rgb, broad, "J")
    return balance(nebula, light, key)


def panels(out):
    pics = [Image.open(out / f"N159_{k}.jpg") for k in NAMES]
    font = ImageFont.truetype("/mnt/c/Windows/Fonts/msjhbd.ttc", 23)
    w, h = 510, 330
    sheet = Image.new("RGB", (3 * w + 48, 62 + 3 * (h + 12)), "#0c111a")
    draw = ImageDraw.Draw(sheet)
    for i, (k, name) in enumerate(NAMES.items()):
        xpos = 12 + (w + 12) * i
        draw.text(
            (xpos + 4, 31), k + "　" + name, font=font, anchor="lm", fill="#edf3ff"
        )
        for n, (_, x, y) in enumerate(REGIONS):
            section = pics[i].crop((x - w // 2, y - h // 2, x + w // 2, y + h // 2))
            sheet.paste(section, (xpos, 62 + (h + 12) * n))
    for pic in pics:
        pic.close()
    sheet.save(out / "Details.jpg", quality=98, subsampling=0, icc_profile=base.icc())
    sheet.crop((0, 0, sheet.width, 62 + 2 * (h + 12))).save(
        out / "Dark_clouds.jpg", quality=98, subsampling=0, icc_profile=base.icc()
    )


def compare(d, out):
    shutil.copyfile(d / "22_N159_tests/N159_J.jpg", out / "N159_J.jpg")
    base.sheets(out, HUES, NAMES)
    panels(out)
    base.browser(out, HUES, NAMES)
    file = out / "N159_compare.html"
    html = file.read_text(encoding="utf8")
    start = html.index('<button data-view=".47')
    end = html.index('<button data-view=".18', start)
    presets = "".join(
        f'<button data-view="{x / 2600:.5f},{y / 2904:.5f},5">{name}</button>\n'
        for name, x, y in REGIONS
    )
    file.write_text(html[:start] + presets + html[end:], encoding="utf8")


def render(d, t, out):
    cv.setNumThreads(6)
    out.mkdir(parents=True, exist_ok=True)
    base.prints(t, out, sky_fn=j.sky, mix_fn=mix, keys="KL")
    compare(d, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(6)
    with tempfile.TemporaryDirectory(prefix="n159_tint_", dir=Path.home()) as work:
        t = Path(work)
        base.prepare(args.root, t)
        base.star_cache(t)
        render(args.root, t, args.out or args.root / "23_N159_color")
