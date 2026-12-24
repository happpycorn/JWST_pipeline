"""Apply the chosen GraXpert blend to one HST mosaic on the wallpaper frame.

Method `gxn_blend` of `ic2163_denoise`: noise-normalized input, used only where the
local noise exceeds the usual grain. Gaps stay NaN and REMOVED keeps the difference.
"""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

from scripts.ic2163_denoise import blend, graxpert_even, load, noise_maps, normal


def main(path, work, dest, graxpert):
    cv2.setNumThreads(3)
    work.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    a, w, ok = load(path)
    maps, _ = noise_maps(a, w)
    level = float(np.median(maps[0][normal(w)]))
    clean = graxpert_even(a, maps, work, path.stem, graxpert)
    out = np.where(ok, blend(a, clean, maps, level), np.nan).astype("f4")
    with fits.open(path) as h:
        head = h["SCI"].header.copy()
    for key in ("CHECKSUM", "DATASUM"):
        head.remove(key, ignore_missing=True)
    head["METHOD"] = "graxpert_blend"
    head["GRAINLEV"] = (level, "Finest-plane grain kept")
    head["HISTORY"] = "GraXpert 3.0.2 after noise normalization, blended by noise."
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.ImageHDU(out, head, name="SCI"),
            fits.ImageHDU(np.where(ok, a - out, np.nan).astype("f4"), name="REMOVED"),
            fits.ImageHDU(w, name="WHT"),
        ]
    ).writeto(dest / path.name, checksum=True)
    print(path.stem, "grain", round(level, 5), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("dest", type=Path)
    run = os.path.expanduser("~/tools/graxpert/run.sh")
    p.add_argument("--graxpert", default=run)
    main(**vars(p.parse_args()))
