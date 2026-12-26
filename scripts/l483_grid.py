"""Put the six L483 Stage 3 mosaics on one grid, straight from 04_stage3.

    python -m scripts.l483_grid TARGET_DIR F444W_CLEAR.fits OUTPUT_DIR

Pixels stay linear and signed. Each output has the band in DISPLAY (NaN where nothing
was observed) and the original coverage in FOOTPRINT. The grid is the one of F200W.
"""

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates, spline_filter

BANDS = ("F115W", "F187N", "F200W", "F335M", "F444W", "F470N")
FOLDER = {"F470N": "F444W;F470N"}


def source(root, band):
    name = FOLDER.get(band, band)
    return root / name / "04_stage3" / f"L483_{name}_final_i2d.fits"


def write(path, a, head, cover, note):
    h = head.copy()
    h["HISTORY"] = note
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.ImageHDU(a.astype("f4"), h, name="DISPLAY"),
            fits.ImageHDU(cover.astype("u1"), h, name="FOOTPRINT"),
        ]
    ).writeto(path, overwrite=True)


def main(root, clear, dest):
    """clear: F444W restacked by l483_f444w, without the F470N exposures."""
    dest.mkdir(parents=True, exist_ok=True)
    head = WCS(fits.getheader(source(root, "F200W"))).to_header()
    shape = fits.getdata(source(root, "F200W")).shape
    for band in BANDS:
        with fits.open(clear if band == "F444W" else source(root, band)) as h:
            a, w = h[0].data.astype("f4"), WCS(h[0].header)
        good = np.isfinite(a)
        # Both are plain TAN grids with north up, so the mapping is affine to 1e-3 px.
        yy, xx = np.meshgrid([0, shape[0] - 1], [0, shape[1] - 1], indexing="ij")
        px, py = w.world_to_pixel(WCS(head).pixel_to_world(xx.ravel(), yy.ravel()))
        design = np.stack([yy.ravel(), xx.ravel(), np.ones(4)], 1)
        my, mx = (np.linalg.lstsq(design, v, rcond=None)[0] for v in (py, px))
        error = max(abs(design @ my - py).max(), abs(design @ mx - px).max())
        assert error < 0.02, error
        fill = np.where(good, a, np.nanmedian(a))
        coef = spline_filter(fill, 3, output="f4")
        out, hit = np.empty(shape, "f4"), np.empty(shape, "f4")
        for j in range(0, shape[0], 256):
            y, x = np.mgrid[j : min(j + 256, shape[0]), : shape[1]].astype("f8")
            at = [my[0] * y + my[1] * x + my[2], mx[0] * y + mx[1] * x + mx[2]]
            out[j : j + 256] = map_coordinates(coef, at, order=3, prefilter=False, mode="nearest")
            hit[j : j + 256] = map_coordinates(good.astype("f4"), at, order=1, cval=0)
        ok = hit > 0.999
        out[~ok] = np.nan
        write(dest / f"{band}.fits", out, head, ok, f"{band}: cubic resampling of Stage 3.")
        print(band, "scale", round(1 / my[0], 4), "valid", round(float(ok.mean()), 4), flush=True)


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:4]))
