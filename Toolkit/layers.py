"""Band files on a common grid.

DISPLAY holds linear signed pixels with NaN outside the support, FOOTPRINT the support.
OBSERVED, where present, keeps the pixels that were really measured after a repair.
"""

from pathlib import Path

import numpy as np
from astropy.io import fits


def read(path):
    """Pixels, support and header of one band."""
    with fits.open(path) as h:
        a = h["DISPLAY"].data.astype("f4")
        good = np.isfinite(a)
        if "FOOTPRINT" in h:
            good &= h["FOOTPRINT"].data > 0
        return a, good, h["DISPLAY"].header.copy()


def write(path, a, head, cover, *notes, observed=None):
    h = head.copy()
    for line in notes:
        h["HISTORY"] = line
    hdus = [
        fits.PrimaryHDU(),
        fits.ImageHDU(a.astype("f4"), h, name="DISPLAY"),
        fits.ImageHDU(cover.astype("u1"), h, name="FOOTPRINT"),
    ]
    if observed is not None:
        hdus.append(fits.ImageHDU(observed.astype("u1"), h, name="OBSERVED"))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList(hdus).writeto(path, overwrite=True)


def replace(source, path, a, *notes):
    """Copy a band file with new pixels and unchanged support."""
    with fits.open(source) as h:
        h["DISPLAY"].data = a.astype("f4")
        for line in notes:
            h["DISPLAY"].header["HISTORY"] = line
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        h.writeto(path, overwrite=True)
