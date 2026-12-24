"""Bring the repaired F336W and F439W layers onto the wallpaper frame.

GraXpert left streaks in F336W, so the V10 and V11 repairs stay in use. Only the
area they never covered takes the wallpaper mosaic, after a starlet denoise. The
two meet over a 60 px feather. These layers set color, not fine detail.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

from scripts.ic2163_denoise import load, multiscale, noise_maps
from scripts.ic2163_grid import REPAIRED, read
from scripts.ic2163_wide import resample

FEATHER = 60


def join(inner, outer, reach=FEATHER):
    """Feather from outer to inner. Either side alone is used where only it exists."""
    a, b = np.isfinite(inner), np.isfinite(outer)
    solid = cv2.morphologyEx(a.astype("uint8"), cv2.MORPH_CLOSE, np.ones((9, 9), "uint8"))
    # The frame edge itself is not a seam.
    border = np.pad(solid, reach + 1, mode="edge")
    depth = cv2.distanceTransform(border, cv2.DIST_L2, 5)[
        reach + 1 : -reach - 1, reach + 1 : -reach - 1
    ]
    t = np.clip(depth / reach, 0, 1)
    t = np.where(a & b, t * t * (3 - 2 * t), a)
    out = np.where(a, inner, 0) * t + np.where(b, outer, 0) * (1 - t)
    return np.where(a | b, out, np.nan).astype("f4"), t.astype("f4")


def main(root, hst, dest):
    cv2.setNumThreads(2)
    dest.mkdir(parents=True, exist_ok=True)
    for band, name in REPAIRED.items():
        path = hst / f"{band}.fits"
        base, ref, unit = read(path)
        a, w, ok = load(path)
        outer = np.where(ok, multiscale(a, noise_maps(a, w)[0]), np.nan)
        old, wcs, old_unit = read(root / "HST" / name)
        assert unit == old_unit
        inner = resample(old, wcs, ref, base.shape, (0, 0))
        both = np.isfinite(inner) & np.isfinite(outer)
        smooth = [cv2.blur(np.where(both, z, 0), (61, 61)) for z in (inner, outer)]
        mass = cv2.blur(both.astype("f4"), (61, 61))
        use = both & (mass > 0.9)
        step = ((smooth[0] - smooth[1]) / np.maximum(mass, 0.01))[use]
        out, share = join(inner, outer)
        rim = use & (share > 0.05) & (share < 0.95)
        near = ((smooth[0] - smooth[1]) / np.maximum(mass, 0.01))[rim]
        head = ref.to_header()
        head["BUNIT"], head["FILTER"] = unit, band
        head["HISTORY"] = f"{name} inside its footprint, wallpaper mosaic outside."
        fits.HDUList(
            [
                fits.PrimaryHDU(),
                fits.ImageHDU(out, head, name="DISPLAY"),
                fits.ImageHDU(share, name="SHARE"),
            ]
        ).writeto(dest / f"{band}.fits", checksum=True)
        print(
            band,
            "coverage",
            round(float(np.isfinite(out).mean()), 4),
            "new area",
            round(float((np.isfinite(out) & (share == 0)).mean()), 4),
            "level step all / seam",
            np.round([np.median(step), np.median(near)], 4),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("hst", type=Path)
    p.add_argument("dest", type=Path)
    main(**vars(p.parse_args()))
