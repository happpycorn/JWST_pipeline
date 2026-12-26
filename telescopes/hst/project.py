"""Drizzle single chips onto a grid, with the group cosmic ray flags and registrations."""

import json

import numpy as np
from astropy.io import fits
from drizzlepac.adrizzle import do_driz
from stwcs.distortion.utils import output_wcs
from stwcs.wcsutil import HSTWCS

UNIT = "1e-20 erg / (Angstrom s cm2)"


def good_pixels(dq, bits):
    return (dq.astype("uint16") & (65535 - int(bits))) == 0


def cosmic_rays(signal, bad):
    """Detector-frame search for a lone exposure. Needs astroscrappy 1.3.0, which the
    HST environment does not include. `python -m telescopes.hst` adds its folder, see there."""
    from astroscrappy import detect_cosmics

    return detect_cosmics(signal, inmask=bad, sigclip=5, readnoise=3.2, niter=3)[0]


def planes(shape):
    return np.zeros(shape, "f4"), np.zeros(shape, "f4"), np.zeros(shape, "i4")


def deposit(out, h, chip, good, w, e, number, area=1):
    """Add one chip exposure to `out` in 1e-20 f_lambda per output pixel.

    `e` holds sky, photflam, seconds and scale. Drizzle accounts for the pixel area of
    the 0.05 arcsec grid. `area` divides for a coarser one.
    """
    a = h["SCI", chip].data.astype("f4")
    a[~good] = 0
    a -= e["sky"]
    a *= e["photflam"] * 1.0e20 / e["seconds"] / area
    do_driz(
        a,
        HSTWCS(h, ext=("SCI", chip)),
        good.astype("f4"),
        w,
        *out,
        e["seconds"],
        "cps",
        e["seconds"],
        wcslin_pscale=e["scale"],
        uniqid=number,
        fillval="0",
    )


def registration(groups, key, source="registration"):
    info = json.loads((groups / f"{key}/{source}.json").read_text())
    if info["n"] < 8:
        raise ValueError("Registration uncertain " + key)
    return np.array(info["matrix"])


def exposure(h, chip, name):
    """What `deposit` needs to know about one chip."""
    head = h["SCI", chip].header
    source = HSTWCS(h, ext=("SCI", chip))
    return {
        "file": name,
        "scale": output_wcs([source], undistort=True).pscale,
        "sky": head.get("MDRIZSKY", 0.0),
        "seconds": h[0].header["EXPTIME"],
        "photflam": head.get("PHOTFLAM", h[0].header.get("PHOTFLAM")),
    }


def layer(groups, key, meta, chip, w, shape, *, single=True):
    """Stack the exposures of one chip. `single` allows the lone-exposure search."""
    out = planes(shape)
    records = []
    for number, entry in enumerate(meta["inputs"], 1):
        with fits.open(groups / f"{key}/{entry['name']}") as h:
            e = exposure(h, chip, entry["name"])
            signal = h["SCI", chip].data.astype("f4")
            good = good_pixels(h["DQ", chip].data, meta["params"]["final_bits"])
            good &= np.isfinite(signal)
            e["extra_cr"] = 0
            if single and len(meta["inputs"]) == 1:
                cr = cosmic_rays(signal, ~good)
                e["extra_cr"] = int(cr.sum())
                good &= ~cr
            deposit(out, h, chip, good, w, e, number)
            records.append(e)
    return *out, records


def write_layer(path, sci, wt, ctx, grid):
    """Cut a layer to its coverage. XSTART and YSTART are its zero-based position."""
    ok = (wt > 0) & (ctx > 0) & np.isfinite(sci)
    if not ok.any():
        return 0
    y, x = (np.flatnonzero(ok.any(axis=i)) for i in (1, 0))
    sl = np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]
    sci[~ok] = np.nan
    wt[~ok] = 0
    ctx[~ok] = 0
    h = grid.wcs()[sl].to_header()
    h["XSTART"], h["YSTART"] = int(x.min()), int(y.min())
    h["FILTER"], h["LAYER"] = path.stem[:5], path.stem
    h["BUNIT"] = UNIT
    hdus = [
        fits.PrimaryHDU(sci[sl], h),
        fits.ImageHDU(wt[sl], name="WHT"),
        fits.ImageHDU(ctx[sl].astype("uint8"), name="CTX"),
    ]
    fits.HDUList(hdus).writeto(path, checksum=True, overwrite=True)
    return int(ok.sum())


def chips(meta):
    return range(1, len(meta["inputs"][0]["chips"]) + 1)


def group(groups, key, grid, layers, source="registration"):
    """Write every chip of a group that falls on the grid. Returns the exposure records."""
    meta = json.loads((groups / f"{key}/run.json").read_text())
    w = grid.registered(registration(groups, key, source))
    records = []
    for chip in chips(meta):
        name = f"{key}_{chip}"
        *data, exposures = layer(groups, key, meta, chip, w, grid.shape)
        pixels = write_layer(layers.new(name + ".fits"), *data, grid)
        records.append({"name": name, "exposures": exposures, "pixels": pixels})
        print(name, pixels, flush=True)
    return records
