"""Put mosaics on one grid without changing their signed linear pixels."""

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates, spline_filter

from . import layers


def affine(source, target, shape):
    """Rows of an affine map from target to source pixels, checked to 0.02 px at the corners."""
    yy, xx = np.meshgrid([0, shape[0] - 1], [0, shape[1] - 1], indexing="ij")
    px, py = source.world_to_pixel(target.pixel_to_world(xx.ravel(), yy.ravel()))
    design = np.stack([yy.ravel(), xx.ravel(), np.ones(4)], 1)
    my, mx = (np.linalg.lstsq(design, v, rcond=None)[0] for v in (py, px))
    error = max(abs(design @ my - py).max(), abs(design @ mx - px).max())
    if error > 0.02:
        raise ValueError(f"The two grids differ by more than an affine map, {error:.3f} px")
    return my, mx


def cubic(a, my, mx, shape):
    """Cubic spline samples and the pixels whose neighbours were all observed."""
    good = np.isfinite(a)
    coef = spline_filter(np.where(good, a, np.nanmedian(a)), 3, output="f4")
    out, hit = np.empty(shape, "f4"), np.empty(shape, "f4")
    for j in range(0, shape[0], 256):
        y, x = np.mgrid[j : min(j + 256, shape[0]), : shape[1]].astype("f8")
        at = [my[0] * y + my[1] * x + my[2], mx[0] * y + mx[1] * x + mx[2]]
        out[j : j + 256] = map_coordinates(coef, at, order=3, prefilter=False, mode="nearest")
        hit[j : j + 256] = map_coordinates(good.astype("f4"), at, order=1, cval=0)
    ok = hit > 0.999
    out[~ok] = np.nan
    return out, ok


def common_grid(sources, reference, dest):
    """Resample {band: Stage 3 mosaic} to the grid of the reference band."""
    with fits.open(sources[reference]) as h:
        shape = h[0].shape
        head = WCS(h[0].header).to_header()
    for band, path in sources.items():
        with fits.open(path) as h:
            a, w = h[0].data.astype("f4"), WCS(h[0].header)
        my, mx = affine(w, WCS(head), shape)
        out, ok = cubic(a, my, mx, shape)
        layers.write(dest / f"{band}.fits", out, head, ok, f"{band}: cubic resampling of Stage 3.")
        print(band, "scale", round(1 / my[0], 4), "valid", round(float(ok.mean()), 4), flush=True)
