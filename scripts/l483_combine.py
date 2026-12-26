"""Screen the L483 star field once over the starless picture and write the finals.

    python -m scripts.l483_combine SL_stretched.fits stars_stretched.fits OUTPUT_DIR NAME

Writes NAME.fits (RGB, [0,1], bottom-up, NaN outside), NAME.tif (16-bit) and NAME.jpg, north
up and east left. Stars stop at the edge of the nebula picture.
"""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from astropy.io import fits

if __name__ == "__main__":
    dest, name = Path(sys.argv[3]), sys.argv[4]
    dest.mkdir(parents=True, exist_ok=True)
    with fits.open(sys.argv[1]) as h:
        sky, head = h[0].data.astype("f4"), h[0].header
        seen = h["FOOTPRINT"].data > 0
    star = fits.getdata(sys.argv[2]).astype("f4")
    assert sky.shape == star.shape and np.nanmin(sky) >= 0 and np.nanmax(sky) <= 1
    sky, star = np.where(seen, sky, np.nan), np.where(seen, star, 0)
    out = 1 - (1 - sky) * (1 - star.clip(0, 1))
    head["HISTORY"] = "Screen of the starless picture and the rebuilt star field, once."
    fits.writeto(dest / f"{name}.fits", out.astype("f4"), head, overwrite=True)
    top = np.moveaxis(np.nan_to_num(out)[::-1, ::-1], 0, 2)  # BGR, top row first
    top = np.ascontiguousarray(top)
    cv.imwrite(str(dest / f"{name}.tif"), np.uint16(top * 65535 + 0.5))
    noise = np.random.default_rng(1).random(top.shape, "f4")
    cv.imwrite(str(dest / f"{name}.jpg"), np.uint8(np.clip(top * 255 + noise, 0, 255)), [cv.IMWRITE_JPEG_QUALITY, 96])
