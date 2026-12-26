"""Put stars back over a starless picture, then level and crop it."""

from pathlib import Path

import cv2 as cv
import numpy as np
from astropy.io import fits

from . import export


def on_screen(rgb):
    """Channel-first, bottom-up FITS pixels as a picture with the top row first."""
    return np.ascontiguousarray(np.moveaxis(np.nan_to_num(rgb)[:, ::-1], 0, 2))


def add_stars(sky_path, star_path, dest, name):
    """Screen the star layer once. Stars stop at the edge of the nebula picture."""
    with fits.open(sky_path) as h:
        sky, head = h[0].data.astype("f4"), h[0].header
        seen = h["FOOTPRINT"].data > 0
    star = fits.getdata(star_path).astype("f4")
    if sky.shape != star.shape or np.nanmin(sky) < 0 or np.nanmax(sky) > 1:
        raise ValueError("Both layers must be stretched pictures on one grid")
    sky, star = np.where(seen, sky, np.nan), np.where(seen, star, 0)
    out = 1 - (1 - sky) * (1 - star.clip(0, 1))
    head["HISTORY"] = "Screen of the starless picture and the rebuilt star field, once."
    Path(dest).mkdir(parents=True, exist_ok=True)
    fits.writeto(Path(dest) / f"{name}.fits", out.astype("f4"), head, overwrite=True)
    export.pair(dest, name, on_screen(out))


def largest(good, row):
    """Rows and columns of the largest full rectangle that is symmetric about `row`."""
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


def level(path, dest, name, angle, centre, trim=0, pad=200):
    """Turn a picture so its spikes are level and crop it around one row.

    `angle` is anticlockwise from the rows and `centre` a bottom-up pixel that ends halfway
    up. The crop is the largest without empty pixels, less `trim` columns on the right.
    """
    a = fits.getdata(path).astype("f4")
    seen = np.ascontiguousarray(np.isfinite(a).all(0)[::-1])
    a = on_screen(a)
    x, y = centre[0], len(seen) - 1 - centre[1]
    m = cv.getRotationMatrix2D((x, y), -angle, 1)
    m[:, 2] += pad
    size = (seen.shape[1] + 2 * pad, seen.shape[0] + 2 * pad)
    turned = np.clip(cv.warpAffine(a, m, size, flags=cv.INTER_LANCZOS4), 0, 1)
    inner = cv.erode(seen.astype("u1"), np.ones((9, 9), "u1")).astype("f4")
    t, b, l, r = largest(cv.warpAffine(inner, m, size) > 0.999, y + pad)
    out = turned[t:b, l : r - trim]
    export.pair(dest, name, out)
    print("crop", out.shape[1], "x", out.shape[0], "centre", x + pad - l, y + pad - t)
