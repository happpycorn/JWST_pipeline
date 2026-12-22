"""Place a supplied, measured PSF on a single-band image grid."""

import csv
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.ndimage import shift


def render_model(image, psf_path, catalog_path):
    """Use zero-based FITS array x,y and integrated flux, clipping at image edges."""
    psf = fits.getdata(psf_path).astype(np.float64)
    if (psf.ndim != 2 or any(n % 2 == 0 for n in psf.shape)
            or not np.isfinite(psf).all() or psf.sum() <= 0):
        raise ValueError("Supply a finite, odd-sized 2D PSF with positive sum")
    psf /= psf.sum()
    # Padding retains flux when shifting a finite stamp by a fraction of a pixel.
    psf = np.pad(psf, 1)
    ry, rx = (n // 2 for n in psf.shape)
    height, width = image.shape
    placed = 0
    with Path(catalog_path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"x", "y", "flux"}.issubset(reader.fieldnames or []):
            raise ValueError("Expected CSV columns x,y,flux")
        for row in reader:
            x, y, flux = (float(row[key]) for key in ("x", "y", "flux"))
            if not np.isfinite([x, y, flux]).all() or flux <= 0:
                raise ValueError(f"Invalid coordinates or flux on line {reader.line_num}")
            ix, iy = round(x), round(y)
            left, top = ix - rx, iy - ry
            x0, x1 = max(left, 0), min(ix + rx + 1, width)
            y0, y1 = max(top, 0), min(iy + ry + 1, height)
            if x0 >= x1 or y0 >= y1:
                continue
            stamp = shift(psf, (y - iy, x - ix), order=1)
            image[y0:y1, x0:x1] += flux * stamp[y0-top:y1-top, x0-left:x1-left]
            placed += 1
    if not placed:
        raise ValueError("No catalog stamps intersect this image")
