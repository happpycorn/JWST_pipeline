"""Keep the part of the restoration that independent bands confirm.

    python -m scripts.l483_trust STARLESS_DIR RELATIVE_DIR RESTORED_DIR CATALOG.npz OUTPUT_DIR

On L483 cloud away from stars, detail from 1.5 px up repeats between separately exposed bands
(correlation mostly .6 to .9, zero when shifted) and the restoration does not lower that. Below
1 px it is mostly noise. So the restoration correction loses its finest scale, and it fades out
where a star was removed, since there it only sharpens the residual into a ring.
"""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from astropy.io import fits

from scripts.l483_restore import BANDS
from scripts.l483_seams import upsample

FINE = 0.9     # px, sigma that removes the unconfirmed scale from the correction
RADIUS = 11    # px around a removed star without any correction
FADE = 4       # px, softness of that edge


def star_weight(shape, pos, radius=RADIUS, fade=FADE):
    """1 away from stars, 0 on them, with a smooth edge."""
    m = np.ones(shape, "u1")
    for x, y in np.asarray(pos):
        cv.circle(m, (round(float(x)), round(float(y))), radius + 2 * fade, 0, -1)
    d = cv.distanceTransform(1 - m, cv.DIST_L2, 5)
    t = np.clip(d / (2 * fade), 0, 1)
    return (1 - t * t * (3 - 2 * t)).astype("f4")


def trusted(before, after, weight, fine=FINE):
    """before + the confirmed part of (after - before); missing pixels stay missing."""
    good = np.isfinite(before) & np.isfinite(after)
    w = good.astype("f4")
    c = cv.GaussianBlur(np.where(good, after - before, 0).astype("f4"), (0, 0), fine)
    c /= np.maximum(cv.GaussianBlur(w, (0, 0), fine), 1e-3)
    return np.where(good, before + weight * c, before).astype("f4")


def main(source, relative, restored, catalog, dest):
    dest.mkdir(parents=True, exist_ok=True)
    pos = np.load(catalog)["pos"]
    weight = None
    for band in BANDS:
        with fits.open(source / f"{band}.fits") as h:
            x = h["DISPLAY"].data.astype("f4")
            if band == "F470N":
                x -= upsample(fits.getdata(relative / f"{band}_offset.fits").astype("f4"), x.shape)
            if weight is None:
                weight = star_weight(x.shape, pos)
            h["DISPLAY"].data = trusted(x, fits.getdata(restored / f"{band}.fits", "DISPLAY"), weight)
            h["DISPLAY"].header["HISTORY"] = "53A restoration without its finest scale and star sites."
            h.writeto(dest / f"{band}.fits", overwrite=True)


if __name__ == "__main__":
    main(*(Path(p) for p in sys.argv[1:6]))
