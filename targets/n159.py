"""N159, JWST NIRCam, proposal 5114. Version 55 is the adopted picture."""

import argparse
from pathlib import Path

import numpy as np
import tifffile
from astropy.io import fits

from telescopes.jwst.selection import Selection
from Toolkit import export, starfield
from Toolkit.unmix import Model

FOLDER = "N159/JWST/Proposal 5114"

# N159S lies five arcminutes south of the main tile and does not overlap it. One canvas
# for both would exceed the memory. Blank background fields are always dropped.
SELECTION = Selection(exclude_targets=("OFF-FIELD", "159S"))

SPECTRUM = Model(
    bands={
        "F115W": 1.154,
        "F140M": 1.404,
        "F210M": 2.093,
        "F212N": 2.120,
        "F300M": 2.996,
        "F335M": 3.365,
        "F360M": 3.621,
        "F470N": 4.707,
        "F460M": 4.624,
    },
    continuum={
        "continuum_blue": "F115W",
        "continuum_mid": "F300M",
        "continuum_red": "F460M",
    },
    features={
        "H2_212_excess": "F212N",
        "PAH_335_excess": "F335M",
        "line_470_excess": "F470N",
    },
    # Medium over narrow response at the line, STScI Pandeia 5.0 throughputs.
    leaks={("F212N", "F210M"): 0.12659435227839202, ("F470N", "F460M"): 0.2137845027006984},
    clipped="F212N",  # Siril cut its negative values to zero.
)

WIDTH, HEIGHT = 10400, 11616
STARS = 308213
MEASUREMENTS = "35_N159_V5_1/source/measurements.npz"
SKY = "53D_N159_AColorC/SL53D_stretched.fits"
FINAL = "55_N159_Global54F/N159_55_54F.tif"


def picture(p, *options):
    """Star field over the starless layer. Options: --crop X Y W H, --verify, --threads."""
    ap = argparse.ArgumentParser(prog="n159 picture")
    ap.add_argument("--crop", nargs=4, type=int, default=(0, 0, WIDTH, HEIGHT))
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--verify", action="store_true", help="compare with the saved TIFF and stop")
    args = ap.parse_args(options)
    x, y, w, h = args.crop
    if not (0 <= x < x + w <= WIDTH and 0 <= y < y + h <= HEIGHT):
        ap.error(f"The crop must fit inside {WIDTH} by {HEIGHT}")
    with np.load(p.data / MEASUREMENTS, allow_pickle=False) as z:
        light, tint = starfield.amplitude(z["core"], z["wing"])
        points = starfield.catalog(z["pos"], light, tint)
    if len(points) != STARS:
        raise ValueError("Expected the version 5.1 catalog, including stars off the frame")
    lc = starfield.render(points, args.crop, threads=args.threads)
    out = np.empty((h, w, 3), "u2")
    with fits.open(p.data / SKY, memmap=True) as f:
        head = f[0].header
        if (head["LAYER"], head["ROWORDER"]) != ("SL53D_stretched", "BOTTOM-UP"):
            raise ValueError("Wrong starless layer")
        sky = f[0].data[:, ::-1]
        for j in range(0, h, 128):
            part = np.s_[j : min(h, j + 128)]
            block = sky[:, y + j : y + part.stop, x : x + w]
            out[part] = starfield.composite(block, lc[part])
    if args.verify:
        old = tifffile.memmap(p.data / FINAL, mode="r")[y : y + h, x : x + w]
        if not np.array_equal(old, out):
            raise ValueError("The picture differs from the saved version 55")
        print(f"Identical to the saved version 55 across {w * h:,} pixels")
        return
    dest = Path(p.work) / "picture"
    dest.mkdir(parents=True, exist_ok=False)
    export.tiff16(dest / "N159_55.tif", out, "JWST 5114 / N159 / 53D nebula, 54F stars")
    small = np.uint8(out >> 8)
    export.jpeg(dest / "N159_55.jpg", small)
    export.jpeg(dest / "N159_55_rot180.jpg", small[::-1, ::-1])


STEPS = (picture,)
