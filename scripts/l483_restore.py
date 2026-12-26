"""Relative F470N offsets, then the 53A restoration on each starless L483 band.

    python -m scripts.l483_restore STARLESS_DIR RELATIVE_DIR PSF.fits OUTPUT_DIR [BAND ...]

N159 subtracted its narrowband offsets after star removal as well. The F187N offsets are
left out: on held-out sky they add seams (see l483_seams.py).
"""

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

from scripts.l483_seams import upsample
from Toolkit.restoration import design, restore_block, statistics

BANDS = ("F115W", "F187N", "F200W", "F335M", "F444W", "F470N")
HALO = 80


def main(source, relative, psf, dest, bands):
    dest.mkdir(parents=True, exist_ok=True)
    cube, hp = fits.getdata(psf, header=True)
    for band in bands:
        with fits.open(source / f"{band}.fits") as h:
            x = h["DISPLAY"].data.astype("f4")
            if band == "F470N":
                x -= upsample(fits.getdata(relative / f"{band}_offset.fits").astype("f4"), x.shape)
                h["DISPLAY"].header["HISTORY"] = f"Subtracted {band}_offset.fits."
            k = next(i for i in range(len(cube)) if hp[f"BAND{i + 1}"] == band)
            kernel = design(cube[k].astype("f8"), "A")
            noise, mid = statistics(x)
            out = np.empty_like(x)
            for j in range(0, len(x), 640):
                lo = max(0, j - HALO)
                out[j : j + 640] = restore_block(x[lo : j + 640 + HALO], kernel, noise, mid)[j - lo : j - lo + 640]
            assert np.array_equal(np.isfinite(x), np.isfinite(out))
            h["DISPLAY"].data = out
            h["DISPLAY"].header["HISTORY"] = f"53A restoration, noise {noise:.5f}, mid {mid:.4f}."
            h.writeto(dest / f"{band}.fits", overwrite=True)
        change = (out - x)[::6, ::6] / mid
        print(band, "noise", round(noise, 5), "mid", round(mid, 4), "correction/mid p1 p99",
              np.round(np.nanpercentile(change, [1, 99]), 4), flush=True)


if __name__ == "__main__":
    a = [Path(p) for p in sys.argv[1:5]]
    main(*a, sys.argv[5:] or BANDS)
