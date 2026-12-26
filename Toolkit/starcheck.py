"""Stars of a survey catalog on an image: positions, widths and the shift between bands.

Widths come from Gaussian fits, so they compare images with each other. They are not a
PSF model. `read` accepts the band files of every telescope in this project.
"""

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from scipy.optimize import least_squares


def scale(w):
    """Pixel side in arcsec."""
    return 3600 * np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix)))


def read(path):
    """Signed image with NaN outside the footprint, its WCS and its unit."""
    with fits.open(path) as h:
        if h[0].header.get("BGTYPE") in ("PLANE", "DETPAT"):
            a = h[0].data.astype("f4")
            np.testing.assert_equal(np.isfinite(a), h["FOOTPRINT"].data)
            return a, WCS(h[0].header), h[0].header["BUNIT"]
        if "DISPLAY" in h:
            a = h["DISPLAY"].data.astype("f4")
            return a, WCS(h["DISPLAY"].header), h["DISPLAY"].header["BUNIT"]
        a = h["SCI"].data.astype("f4")
        ok = (h["WHT"].data > 0) & np.isfinite(a)
        if "FOOTPRINT" in h:
            ok &= h["FOOTPRINT"].data > 0
        a[~ok] = np.nan
        return a, WCS(h["SCI"].header), h["SCI"].header["BUNIT"]


def stars(a, w, t, ref):
    """Fit compact counterparts of catalog t in image a with WCS w.

    Returns {row: [x, y, FWHM arcsec]} with x and y on the grid of `ref`.
    """
    out = {}
    sc = scale(w)
    rad = round(1.2 / sc)
    yy, xx = np.mgrid[-rad : rad + 1, -rad : rad + 1]
    x, y = w.world_to_pixel_values(t["ra"], t["dec"])
    for i, (u, v) in enumerate(zip(x, y)):
        if min(u, v, a.shape[1] - u, a.shape[0] - v) < rad + 2:
            continue
        ix, iy = round(u), round(v)
        stamp = a[iy + yy, ix + xx].astype(float)
        if not np.isfinite(stamp).all():
            continue
        stamp -= np.median(stamp)
        if stamp.max() <= 0:
            continue
        stamp /= stamp.max()
        cy, cx = np.unravel_index(np.argmax(stamp), stamp.shape)
        if np.hypot(cx - rad, cy - rad) * sc > 0.75:
            continue

        def fun(p, stamp=stamp):
            f, dx, dy, s, b = p
            return (f * np.exp(-0.5 * ((xx - dx) ** 2 + (yy - dy) ** 2) / s**2) + b - stamp).ravel()

        fit = least_squares(fun, [1, cx - rad, cy - rad, 1.7, 0], method="lm", max_nfev=55)
        f, dx, dy, s, _ = fit.x
        width = abs(s) * 2.355 * sc
        if (
            f < 0.6
            or np.std(fit.fun) > 0.081
            or not 0.12 < width < 0.88
            or np.hypot(ix + dx - u, iy + dy - v) * sc > 0.7
        ):
            continue
        rx, ry = ref.world_to_pixel_values(*w.pixel_to_world_values(ix + dx, iy + dy))
        out[i] = [float(rx), float(ry), float(width)]
    return out


def catalog(path):
    """Gaia table, brightest first."""
    t = Table.read(path, format="ascii.csv")
    return t[np.argsort(t["phot_g_mean_mag"])]


def shift(records, band, other):
    """Median offset in pixels between the common stars of two bands."""
    same = sorted(set(records[band]) & set(records[other]))
    d = np.array([np.subtract(records[band][i], records[other][i])[:2] for i in same])
    return np.median(d, axis=0)


def align(records, band, reference, bridge=None):
    """Shift of a band against the reference band, on the reference grid.

    With `bridge`, bands that share few stars with the reference are tied to the
    bridge band first. Small offsets between close filters are best measured there.
    """
    if bridge is None or band == bridge:
        return shift(records, band, reference)
    return shift(records, bridge, reference) + shift(records, band, bridge)
