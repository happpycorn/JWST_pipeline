"""L483, JWST NIRCam. Version 11 is the adopted picture."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import binary_fill_holes

import config
from Toolkit import (
    finish,
    layers,
    psf,
    resample,
    restoration,
    seams,
    starfield,
    starfind,
    starfit,
    tone,
    unmix,
)

FOLDER = "L483/JWST"

SPECTRUM = unmix.Model(
    bands={
        "F115W": 1.154,
        "F187N": 1.874,
        "F200W": 1.990,
        "F335M": 3.365,
        "F444W": 4.421,
        "F470N": 4.707,
    },
    continuum={
        "continuum_blue": "F115W",
        "continuum_mid": "F335M",
        "continuum_red": "F444W",
    },
    features={"PaA_187_excess": "F187N", "H2_470_excess": "F470N"},
    # Broad over narrow response at the line, STScI Pandeia 5.0 throughputs.
    leaks={("F187N", "F200W"): 0.05239012613325631, ("F470N", "F444W"): 0.0421800099287556},
    iterations=250,
)

BANDS = tuple(SPECTRUM.bands)
PIX = 0.0307  # arcsec, the grid of F200W
WAVEFRONT = "O2024091501-NRCA3_FP1-1.fits"  # 9.7 hours before the observation
PROTOSTAR = (3195.0, 2381.0)

# F470N gains from offsets relative to F444W. F187N gained new seams on held-out sky, so
# its offsets are only a check.
OFFSETS = {"F470N": "F444W"}
OFFSET_CHECKS = {"F187N": "F200W", "F115W": "F335M", "F200W": "F335M"}

# Sky pedestal and unit that bring each band to the contrast StarNet saw on N159.
LEVEL = {
    "F115W": (0.40, 0.25),
    "F187N": (0.33, 0.35),
    "F200W": (0.38, 0.30),
    "F335M": (0.20, 0.30),
    "F444W": (0.38, 0.40),
    "F470N": (0.38, 0.50),
}
LONG = ("F470N", "F444W", "F335M")
SHORT = ("F200W", "F187N", "F115W")
RAYS = (
    # The lower-right ray of a star far outside the frame.
    (None, {"p0": (3432.0, 8.0), "p1": (4554.0, 2100.0)}),
    # The upper ray of the star off the right edge has too few pixels for a fit.
    (LONG, {"p0": (4668.0, 4358.0), "p1": (4505.0, 4620.0), "half": 1.7, "reach": 160}),
)

# Isolated stars that are unsaturated at the inner radius: x, y, radii.
ANGLE_STARS = (
    (959.64, 1626.50, 60, 420),
    (2650.94, 923.25, 50, 260),
    (510.61, 3162.68, 45, 200),
    (990.31, 3699.78, 45, 200),
    (1636.62, 4319.79, 45, 200),
    (2839.5, 3483.6, 45, 200),
    (3042.26, 4379.23, 45, 200),
)
CEILING = 3.8e6  # N159 holds no brighter star. The one off the edge exceeds it.
SPIKE = 1.859  # degrees anticlockwise from the rows, main axis of `angles`

# Luminance mix: x = (value - zero) / scale + offset. The zeros put the sky medians
# (F470N .63, F335M .293, F444W .477, F115W .553 MJy/sr) at .05 .07 .05 .15.
MIX = {
    "warm": (0.474, 3.54, 0.003),
    "mid": (0.200, 1.05, -0.019),
    "red": (0.330, 6.50, 0.027),
    "blue": (0.490, 0.40, -0.008),
}


def source(p, band):
    folder = {"F470N": "F444W;F470N"}.get(band, band)
    return p.data / folder / "04_stage3"


def star_setup(p):
    return starfit.Setup(
        grid=p.work / "grid",
        psf=p.work / "psf",
        work=p.work / "starfit",
        level=LEVEL,
        angle=91.9,
        pix=PIX,
        native=dict.fromkeys(LONG, 0.0628),
        rays=RAYS,
    )


def star_field(p):
    # Median F200W-relative colours of well-measured stars. F115W uses a less reddened
    # star, because half of this field is undetected there.
    colour = np.array([0.12, 0.905, 1.0, 0.665, 0.533, 0.434])
    n159 = np.array([1, 1.0329852, 0.715063, 0.31725103, 0.2186757, 0.13882628])
    return starfind.Field(
        grid=p.work / "grid",
        bands=BANDS,
        sigma=(1.0, 1.0, 1.0, 1.7, 2.0, 2.1),
        short=BANDS[:3],
        long=BANDS[3:],
        sharp="F200W",
        broad=("F115W", "F200W", "F335M", "F444W"),
        cloud=("F335M", "F470N"),
        clean=("F200W", "F444W"),
        scale=tuple(n159[2] * colour),
        centre=PROTOSTAR,
        tint_gain=0.55,
        tint_shift=0.12,
        edge_star={
            "at": (4694.5, 4316.2),
            "like": (959.8, 1626.6),
            "ratio": (0.3, 5.5, 9.3, 32.0, 80.0, 60.0),
            "rays": (121.85, 181.85, 241.85),
        },
    )


def grid(p):
    """Resample the six Stage 3 mosaics to the F200W grid."""
    paths = {b: next(source(p, b).glob("L483_*_final_i2d.fits")) for b in BANDS}
    # The F444W folder also holds six F470N exposures. This restack leaves them out.
    paths["F444W"] = p.data / "07_N159_Order/Bands/L483_F444W_clear_i2d.fits"
    resample.common_grid(paths, "F200W", p.work / "grid")


def offsets(p, *bands):
    """Fit amplifier offsets of F470N, and check the bands that keep theirs."""
    for band, other in {**OFFSETS, **OFFSET_CHECKS}.items():
        if bands and band not in bands:
            continue
        slices = list(source(p, band).glob("*_tweakreg.fits"))
        if len(slices) != (24 if band in LONG else 96):
            raise ValueError(f"Incomplete exposure list for {band}")
        a, b = (p.work / "grid" / f"{n}.fits" for n in (band, other))
        seams.correct(a, b, slices, p.work / "offsets", check=band in OFFSET_CHECKS)


def models(p):
    """STPSF stamps and exit pupils for the observing date, then the 60 arcsec wings."""
    script = Path(__file__).parents[1] / "Toolkit" / "stpsf_models.py"
    subprocess.run(
        [config.STPSF_PYTHON, script, "pupils", WAVEFRONT, p.work / "psf", *BANDS],
        env={**os.environ, "STPSF_PATH": str(config.STPSF_DATA)},
        check=True,
    )
    for band in BANDS:
        psf.far_wings(p.work / "psf", band, PIX)


def stars(p):
    """Find and measure the stars, and list the bright ones to subtract."""
    starfind.detect(star_field(p), p.work / "stars")


def angles(p):
    """Measure the spike angles."""
    found = starfind.spike_angles(star_field(p), ANGLE_STARS, ("F200W", "F335M", "F444W"))
    (p.work / "stars/angles.json").write_text(json.dumps(found, indent=1) + "\n")
    print(found)


def subtract(p, *bands):
    """Fit and subtract the bright stars with their far wings."""
    starfit.subtract(star_setup(p), p.work / "stars/bright.csv", bands or BANDS)


def starless(p):
    """StarNet on the residual, then the repair."""
    s = star_setup(p)
    starfit.network(s, "long", LONG)
    starfit.network(s, "short", SHORT)
    starfit.finish(s, p.work / "starless")


def restore(p, *bands):
    """Measured core widths, then the restoration that independent bands confirm."""
    kernels, catalog = p.work / "PSF_L483.fits", p.work / "stars/catalog.npz"
    if not kernels.exists():
        psf.core_kernels(BANDS, p.work / "grid", p.work / "psf", catalog, kernels, PIX)
    weight = None
    for band in bands or BANDS:
        path = p.work / "starless" / f"{band}.fits"
        shape = fits.getheader(path, "DISPLAY")
        shape = shape["NAXIS2"], shape["NAXIS1"]
        if weight is None:
            weight = restoration.star_weight(shape, np.load(catalog)["pos"])
        offset = None
        if band in OFFSETS:
            cells = fits.getdata(p.work / f"offsets/{band}_offset.fits").astype("f4")
            offset = seams.upsample(cells, shape)
        with fits.open(kernels) as h:
            cube, labels = h[0].data, [h[0].header[f"BAND{i + 1}"] for i in range(len(BANDS))]
        kernel = restoration.design(cube[labels.index(band)].astype("f8"), "A")
        out = p.work / "restored" / f"{band}.fits"
        restoration.restore_layer(path, out, kernel, weight, offset)


def mix(h, w):
    """Red, green and blue mixes. The fitted F187N excess is not used."""

    def scaled(x, name):
        zero, scale, offset = MIX[name]
        return (x - zero) / scale + offset

    blue, mid, red, _, line = h
    row = w[BANDS.index("F470N")]
    warm = scaled(row[1] * mid + row[2] * red + line, "warm")
    middle = scaled(mid, "mid")
    green = 0.47 * middle + 0.095 * warm + 0.435 * scaled(red, "red")
    return np.stack([1.09 * warm, green, 0.73 * middle + 0.37 * scaled(blue, "blue")]).astype("f")


def nebula(p):
    """Components, luminance and colour of the starless picture."""
    folder, dest = p.work / "restored", p.work / "nebula"
    planes, head = [], None
    for band in BANDS:
        a, good, h = layers.read(folder / f"{band}.fits")
        a[~good] = np.nan
        planes.append(a)
        head = head or WCS(h, naxis=2).to_header()
    need = [np.isfinite(planes[BANDS.index(b)]) for b in ("F115W", "F335M", "F444W", "F470N")]
    seen = np.logical_and.reduce(need)
    good = binary_fill_holes(seen)
    order = (3, 4, 0, 2, 1)  # features, then blue, red and mid
    h, w, _ = unmix.signed_layers(SPECTRUM, planes, seen, order)
    detail = planes[BANDS.index("F200W")]
    del planes
    dest.mkdir(parents=True, exist_ok=True)
    tone.store(dest / "components.fits", h, head, "components", good, BUNIT="MJy/sr")
    rgb = mix(h, w)
    del h
    out, flat, used, error = tone.finish(rgb, good, detail=detail)
    note = "Display layer, not photometry."
    tone.store(dest / "linear_RGB.fits", flat, head, "linear_RGB", good, STRETCH="NONE")
    tone.store(dest / "stretched.fits", out, head, "stretched", good, [note], STRETCH="APPLIED")
    text = {"settings": used, "mix": MIX, "luminance_error": error}
    (dest / "settings.json").write_text(json.dumps(text, indent=1))


def star_layer(p):
    """Draw the star field from the catalog."""
    with np.load(p.work / "stars/catalog.npz") as z:
        pos, light, tint = z["pos"], z["amplitude"], z["tint"]
    head = fits.getheader(p.work / "grid/F200W.fits", "DISPLAY")
    w, h = head["NAXIS1"], head["NAXIS2"]
    top = np.c_[pos[:, 0], h - 1 - pos[:, 1]]
    first = json.loads((p.work / "stars/angles.json").read_text())["first_axis"]
    rows = starfield.catalog(top, np.minimum(light, CEILING), tint)
    lc = starfield.render(rows, (0, 0, w, h), first, threads=4)
    rgb = np.empty((3, h, w), "f4")
    for y in range(0, h, 256):
        rgb[:, y : y + 256] = starfield.stretch(lc[y : y + 256])
    path = p.work / "stars/stretched.fits"
    note = "Synthetic star layer, N159 54F profile. Not photometry."
    plain = WCS(head, naxis=2).to_header()
    tone.store(path, rgb[:, ::-1], plain, "stars", notes=[note], STRETCH="APPLIED")


def picture(p):
    """Stars over the nebula, then the levelled crop."""
    dest = p.work / "picture"
    finish.add_stars(
        p.work / "nebula/stretched.fits", p.work / "stars/stretched.fits", dest, "L483"
    )
    finish.level(dest / "L483.fits", dest, "L483_crop", SPIKE, (3196, 2384), trim=100)


STEPS = (
    grid,
    offsets,
    models,
    stars,
    angles,
    subtract,
    starless,
    restore,
    nebula,
    star_layer,
    picture,
)
