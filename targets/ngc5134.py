"""NGC 5134, JWST NIRCam and MIRI. Layers for the color picture finished in Siril."""

import numpy as np
from astropy.io import fits

from telescopes.jwst.pca import _resolve_band_names
from Toolkit import unmix

FOLDER = "NGC 5134/JWST"

SPECTRUM = unmix.Model(
    bands={
        "F150W": 1.501,
        "F200W": 1.990,
        "F300M": 2.996,
        "F335M": 3.365,
        "F770W": 7.7,
        "F2100W": 21.0,
    },
    continuum={
        "rgb_blue_F150W": "F150W",
        "rgb_green_F300M": "F300M",
        "rgb_red_F770W": "F770W",
    },
    # Its broad background gradient must not set the red layer.
    alone={"longwave_F2100W": "F2100W"},
    zeros_valid=True,
)


# The part of the registered canvas used for the picture, in FITS row order. The files
# Work/cropped_R_* cover it too, but were stretched in Siril after the layers were made.
CROP = np.s_[2397:6633, 1326:4619]


def sequence(folder, prefix):
    """Files of one Siril sequence, in the band order of the model."""
    files = sorted(folder.glob(f"{prefix}R_*.fits"))
    bands = _resolve_band_names(files, folder)
    if bands != list(SPECTRUM.bands):
        raise ValueError(f"{prefix}R holds {bands}, expected {list(SPECTRUM.bands)}")
    return files


def crop(p):
    """Cut the registered images to the picture and mark the observed pixels."""
    out = p.work / "crop"
    out.mkdir(parents=True, exist_ok=True)
    seen = True
    for band, path in zip(SPECTRUM.bands, sequence(p.data / "Work", "")):
        image = fits.getdata(path)[CROP]
        fits.writeto(out / f"{band}.fits", image, overwrite=True)
        seen &= np.isfinite(image) & (image != 0)
    cover = np.where(seen, 1, np.nan).astype("f4")
    fits.writeto(out / "coverage.fits", cover, overwrite=True)


def starless(p):
    """Blue, green, red and 21 micron layers of the starless crops."""
    # StarNet fills unobserved pixels, so the original crops define the coverage.
    seen = [p.work / "crop" / "coverage.fits"] * len(SPECTRUM.bands)
    files = sequence(p.data / "Work", "starless_cropped_")
    unmix.run(SPECTRUM, files, p.work / "starless", coverage=seen)


def with_stars(p):
    """The same layers with stars, on the basis of the starless crops."""
    seen = [p.work / "crop" / "coverage.fits"] * len(SPECTRUM.bands)
    files = [p.work / "crop" / f"{band}.fits" for band in SPECTRUM.bands]
    unmix.run(SPECTRUM, files, p.work / "with_stars", p.work / "starless", seen)


STEPS = (crop, starless, with_stars)
