"""Level the horizontal diffraction spikes of a finished L483 picture and crop it.

    python scripts/l483_crop.py L483_07.fits OUTPUT_DIR NAME

The picture turns by the measured spike angle around the protostar, which ends up halfway
between the top and the bottom. The crop is the largest one with that center and no empty pixel.
Writes NAME.tif (16-bit) and NAME.jpg.
"""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from astropy.io import fits

SPIKE = 1.859  # degrees anticlockwise from the rows, from l483_starfield.py angles
CENTER = (3196, 2384)  # protostar, bottom-up pixels
TRIM = 100  # columns off the right edge, where the off-mosaic star leaves a residue


def largest(good, row):
    """Rows and columns of the largest full rectangle that is symmetric about row."""
    best = (0,)
    ok = np.ones(good.shape[1], bool)
    for h in range(min(row, len(good) - 1 - row)):
        ok &= good[row - h] & good[row + h]
        edge = np.flatnonzero(np.diff(np.r_[0, ok.astype("i1"), 0]))
        if not len(edge):
            break
        k = np.argmax(edge[1::2] - edge[::2])
        left, right = edge[2 * k], edge[2 * k + 1]
        best = max(best, ((right - left) * (2 * h + 1), row - h, row + h + 1, left, right))
    return best[1:]


if __name__ == "__main__":
    dest, name = Path(sys.argv[2]), sys.argv[3]
    a = fits.getdata(sys.argv[1]).astype("f4")
    seen = np.isfinite(a).all(0)
    a = np.ascontiguousarray(np.moveaxis(np.nan_to_num(a)[::-1, ::-1], 0, 2))  # BGR, top row first
    seen = np.ascontiguousarray(seen[::-1])
    x, y = CENTER[0], len(seen) - 1 - CENTER[1]
    m = cv.getRotationMatrix2D((x, y), -SPIKE, 1)  # clockwise on screen
    pad = 200
    m[:, 2] += pad
    size = (seen.shape[1] + 2 * pad, seen.shape[0] + 2 * pad)
    turned = np.clip(cv.warpAffine(a, m, size, flags=cv.INTER_LANCZOS4), 0, 1)
    full = cv.warpAffine(cv.erode(seen.astype("u1"), np.ones((9, 9), "u1")).astype("f4"), m, size) > 0.999
    t, b, l, r = largest(full, y + pad)
    r -= TRIM
    out = turned[t:b, l:r]
    print("crop", out.shape[1], "x", out.shape[0], "protostar at", x + pad - l, y + pad - t, "of", out.shape[1], out.shape[0])
    dest.mkdir(parents=True, exist_ok=True)
    cv.imwrite(str(dest / f"{name}.tif"), np.uint16(out * 65535 + 0.5))
    noise = np.random.default_rng(1).random(out.shape, "f4")
    cv.imwrite(str(dest / f"{name}.jpg"), np.uint8(np.clip(out * 255 + noise, 0, 255)), [cv.IMWRITE_JPEG_QUALITY, 96])
