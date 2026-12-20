"""N159 I and J. Same display lightness, two spatial scales for nebular colour."""

import argparse
import shutil
import tempfile
from pathlib import Path

import cv2 as cv
import n159_palettes as base
import numpy as np

Y = np.float32([0.39, 0.43, 0.18])
NAMES = {"H": "前一版", "I": "全圖固定混色", "J": "保留明暗，柔化色差"}
HUES = {
    "H": [(0.16, 0.41, 0.81), (0.98, 0.69, 0.35), (0.91, 0.31, 0.44)],
    "I": [(0.17, 0.54, 0.76), (0.81, 0.58, 0.36), (0.68, 0.27, 0.30)],
    "J": [(0.23, 0.50, 0.69), (0.77, 0.58, 0.43), (0.65, 0.36, 0.36)],
}


def stretch(rgb):
    # Same global transfer in each channel, including a soft toe near the sky floor.
    x = 0.5 * (rgb + np.hypot(rgb, np.float32(0.079)))
    return 0.042 + 0.925 * np.tanh(0.253 * np.arcsinh(2.45 * x))


def coarse(rgb, step):
    h, w = rgb.shape[:2]
    small = cv.resize(
        rgb, (round(w / step), round(h / step)), interpolation=cv.INTER_AREA
    )
    return cv.resize(base.blur(small, 3), (w, h), interpolation=cv.INTER_CUBIC)


def sky(fields):
    b, m, r, p = fields.transpose(2, 0, 1)
    # Recombine F335M continuum and excess with the existing fixed spectral basis.
    u = (0.77334154 * m + 0.22665846 * r + p - 4) / 54 + 0.003
    green = (
        0.47 * ((m - 2.1) / 16 - 0.019) + 0.095 * u + 0.435 * ((r - 6.5) / 39 + 0.027)
    )
    blue = 0.73 * ((m - 2.1) / 16 - 0.019) + 0.37 * ((b - 4.6) / 12 - 0.008)
    rgb = stretch(np.stack([1.09 * u, green, blue], axis=2))
    del u, green, blue
    light = 0.012 + 0.987 * (rgb @ Y) ** 1.145
    # Fixed, spatially invariant weights. Neither stars nor luminance are convolved.
    broad = 0.22 * rgb
    broad += 0.32 * coarse(rgb, 4)
    broad += 0.46 * coarse(rgb, 52 / 3)
    return light, rgb, broad


def mix(light, rgb, broad, key):
    v = rgb if key == "I" else broad
    ratio = (v / (v @ Y)[:, :, None] - 1) * 2.36
    limit = np.maximum(light / (1 - light) * ratio.max(axis=2), -ratio.min(axis=2))
    roll = (1 + limit**6) ** (-1 / 6)
    result = light[:, :, None] * (1.0 + ratio * roll[:, :, None])
    if (
        not np.allclose(result @ Y, light, atol=2e-6, rtol=0)
        or result.min() < -1e-6
        or result.max() > 1.000001
    ):
        raise ValueError("Unexpected luminance or gamut")
    return np.clip(result, 0, 1)


def render(d, t, out):
    cv.setNumThreads(6)
    out.mkdir(exist_ok=True, parents=True)
    base.prints(t, out, sky_fn=sky, mix_fn=mix, keys="IJ")
    shutil.copyfile(d / "21_N159_color/N159_H.jpg", out / "N159_H.jpg")
    base.sheets(out, HUES, NAMES)
    base.browser(out, HUES, NAMES)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(6)
    with tempfile.TemporaryDirectory(prefix="n159_", dir=Path.home()) as temp:
        cache = Path(temp)
        base.prepare(args.root, cache)
        base.star_cache(cache)
        render(args.root, cache, args.out or args.root / "22_N159_tests")
