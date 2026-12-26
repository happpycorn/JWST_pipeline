"""Compact-source widths, robust sky tiles and coverage confidence of single layers."""

import cv2
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import least_squares

from telescopes.hst.align import peaks

CELL = 20  # Output pixels per sky cell, 1 arcsec.


def read(path):
    with fits.open(path) as h:
        head = h[0].header
        a = h[0].data.astype("f4")
        wt = h["WHT"].data.astype("f4")
        y, x = head["YSTART"], head["XSTART"]
        return a, wt, np.s_[y : y + a.shape[0], x : x + a.shape[1]]


def confidence(wt):
    full = np.percentile(wt[wt > 0][::7], 80)
    return np.minimum(wt / full, 1.0)


def widths(a, conf):
    if min(a.shape) < 25:
        return []
    c = peaks(a, (conf > 0.55) & np.isfinite(a), 6.0)
    stars = []
    dy, dx = np.mgrid[-6:7, -6:7].reshape(2, -1)
    for x, y in np.rint(c[:140]).astype(int):
        cut = a[y + dy, x + dx].astype(float)
        if not np.isfinite(cut).all():
            continue
        v = cut[dx * dx + dy * dy > 24]
        cut -= np.median(v)
        if cut.max() < 6 * np.std(v) or cut.max() <= 0:
            continue
        cut /= cut.max()

        def residual(p, cut=cut):
            h, s, i, j, z = p
            return h * np.exp(-0.5 * ((dx - i) ** 2 + (dy - j) ** 2) / (s * s)) + z - cut

        opt = least_squares(residual, [1, 1.4, 0, 0, 0], max_nfev=30)
        h, s, i, j, _ = opt.x
        if 0.45 < s < 3.5 and np.hypot(i, j) < 1.5 and 0.7 < h < 1.7 and np.std(opt.fun) < 0.102:
            stars.append([float(x + i), float(y + j), float(2.355 * s)])
    return stars


def cells(shape):
    return shape[0] // CELL, shape[1] // CELL


def shrink(a):
    """Mean of each sky cell."""
    return cv2.resize(a, cells(a.shape)[::-1], interpolation=cv2.INTER_AREA)


def cell_sky(grid):
    """Sky position of the cell centers."""
    y, x = np.indices(cells(grid.shape))
    middle = (CELL - 1) / 2
    return grid.wcs().pixel_to_world_values(middle + CELL * x, middle + CELL * y)


def measure(path, shape):
    """Smoothed sky, sky tiles and star widths of one layer."""
    a, wt, sl = read(path)
    c = confidence(wt)
    stars = widths(a, c)
    v = np.zeros(shape, "f4")
    q = np.zeros_like(v)
    ok = (c > 0.4) & np.isfinite(a)
    q[sl] = ok
    valid = a[ok][::6]
    lo, hi = np.percentile(valid, [0.2, 99.8])
    v[sl] = np.where(ok, np.clip(a, lo, hi), 0)
    count = shrink(q)
    t = shrink(v)
    tiles = np.where(count > 0.85, t / np.maximum(count, 0.1), np.nan)
    mass = cv2.GaussianBlur(count, (0, 0), 2.6)
    sky = np.where(mass > 0.93, cv2.GaussianBlur(t, (0, 0), 2.6) / np.maximum(mass, 0.1), np.nan)
    return sky, tiles, stars


def survey_image(path, mask, center, rings, ra, dec):
    """A sky survey image at the given positions, minus its level in the outer ring."""
    a, h = fits.getdata(path, header=True)
    a = a.astype("f4")
    if mask:
        a[fits.getdata(mask) != 0] = np.nan
    w = WCS(h)
    u, v = w.world_to_pixel_values(ra, dec)
    x, y = w.world_to_pixel_values(*center)
    pixel = np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix))) * 3600
    r = np.hypot(np.arange(a.shape[1]) - x, (np.arange(a.shape[0]) - y)[:, None]) * pixel
    regions = [float(np.nanmedian(a[(r >= lo) & (r < hi)])) for lo, hi in rings]
    ok = np.isfinite(a)
    s = gaussian_filter(np.where(ok, a - regions[1], 0), 0.65 / pixel)
    cover = gaussian_filter(ok.astype("f4"), 0.65 / pixel)
    value = map_coordinates(s / np.maximum(cover, 1.0e-6), [v, u], order=1, cval=np.nan)
    value[map_coordinates(cover, [v, u], order=1, cval=0) < 0.9] = np.nan
    return value, regions


def survey(folder, bands, grid, center, rings):
    """Survey light in the sky cells, smoothed like the layers."""
    ra, dec = cell_sky(grid)
    fields = {}
    for band in bands:
        paths = folder / f"sm_{band}.fits", folder / f"sm_{band}_mask.fits"
        a, _ = survey_image(*paths, center, rings, ra, dec)
        m = np.isfinite(a).astype("f4")
        w = cv2.GaussianBlur(m, (0, 0), 2.4)
        clean = np.where(m > 0, a, 0)
        fields[band] = np.where(
            w > 0.95, cv2.GaussianBlur(clean, (0, 0), 2.4) / np.maximum(0.1, w), np.nan
        )
    return fields
