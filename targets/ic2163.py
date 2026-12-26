"""IC 2163 + NGC 2207, HST and JWST MIRI. Version 20 is the adopted wallpaper."""

import argparse
import json

import cv2
import numpy as np
from astropy.io import fits
from PIL import Image

from targets import _ic2163_bands as upstream
from Toolkit import color, components, luminance, starlayer
from Toolkit.starcheck import catalog, read

FOLDER = "IC 2163 + NGC 2207/JWST"

HST, PIX = upstream.HST, upstream.PIX

LAYERS = components.Setup(
    # Factor from 1e-20 erg/(A s cm2) per pixel to MJy/sr, from PHOTPLAM of the WFPC2 frames.
    optical={
        "F336W": (0.06406674217262966, 0.087),
        "F439W": (0.10555178714906727, 0.210),
        "F555W": (0.1681724044700941, 0.312),
        "F814W": (0.3629345238371528, 0.498),
    },
    # Giants: I - [3.6] about 2.0 (Vega), then the usual stellar 8, 11 and 15 micron
    # fractions of 3.6 micron light.
    infrared={"F770W": 0.18, "F1130W": 0.09, "F1500W": 0.055},
    pixel=PIX,
    fwhm=0.60,
    residuals={"RES555": "F555W", "RES336": "F336W"},
    ignore=(0, 260, 171, 420),  # The foreground star group.
)

# Foreground stars. Directions of the CCD columns in the two WFC3 pointings, degrees.
COLUMNS = (60.2, 23.7)
STARS = {
    # A galaxy beside a star: x, y, radius.
    "keep": ((301, 479, 17),),
    # The ghost only shows on the dark sky of the upper-left pointing.
    "ghost": starlayer.Ghost(column=COLUMNS[0], dx=77, dy=57, radius=44),
}
SPOTS = ((36, 550, 10), (46, 611, 9), (60, 710, 10))  # Cosmic-ray scars near the star group.

# Typical strength of YOUNG, DISK, OLD, DUST and EXCESS15 over both galaxies, measured on an
# early fit and kept, so later fits do not shift the colors.
STRENGTH = (
    0.26077815890312195,
    0.5927188396453857,
    0.5896579623222351,
    3.729748010635376,
    0.4613267481327057,
)
SHARE = (0.52, 0.75, 1.0, 0.80)  # Brightness of young, disk, old and dust at that strength.
# sRGB colors of young stars, disk, old stars and dust.
MOODS = {
    "base": [(0.20, 0.52, 1), (0.50, 0.68, 0.98), (1, 0.86, 0.60), (0.98, 0.48, 0.26)],
    "warm": [(0.26, 0.56, 1), (0.58, 0.74, 0.98), (1, 0.87, 0.62), (1, 0.58, 0.24)],
    "dusk": [(0.24, 0.50, 1), (0.62, 0.62, 0.98), (1, 0.84, 0.62), (1, 0.46, 0.36)],
    "gold": [(0.16, 0.58, 1), (0.42, 0.76, 0.94), (1, 0.85, 0.54), (0.97, 0.50, 0.27)],
    "cool": [(0.16, 0.58, 1), (0.42, 0.76, 0.94), (1, 0.88, 0.66), (0.96, 0.54, 0.32)],
}
NUCLEI = [[3190, 1280, 90], [1635, 1890, 60]]  # NGC 2207 and IC 2163: x, y, radius.
WIDTH = {"hst": 0.188, "miri": 0.229}  # FWHM of the sharpened bands, arcsec.
# Version 20: settings of the display step, with the text of their options.
LOOK = {
    "sat": (1.05, "color strength"),
    "toe": (0.0, "how far the last curve lowers the sky"),
    "keep": (0.35, "share of the removed grain to return"),
    "floor": (0.04, "light under the sky, in units of the reference light"),
    "wisp": (3.0, "extra gain of faint dust"),
    "fade": (1.5, "slower fade of the outer light"),
    "hush": (0.6, "how far the hue of faint areas moves to its local mean"),
    "soft": (0.45, "share of faint pixel grain to smooth away"),
    "dim": (1.08, "power on the final brightness, above 1 is darker"),
}
# Screen shapes: crop (left, top, width, height) of the 5000 x 2812 master, then size.
SCREENS = {
    "16x9_3840x2160": ((0, 0, 5000, 2812), (3840, 2160)),
    "16x10_3840x2400": ((0, 0, 4499, 2812), (3840, 2400)),
    "21x9_5120x2160": ((0, 150, 5000, 2109), (5120, 2160)),
}


def source(p, step):
    """Folder with the input of the last steps: this run, else that of version 20."""
    saved = {"bands": "Work/v13_inputs/bands", "layers": "Work/v13_inputs/components"}
    own = p.work / step
    return own if own.is_dir() else p.data / saved[step]


def layers(p):
    """Young, disk and old starlight, dust and warm excess, all at 0.6 arcsec."""
    cv2.setNumThreads(3)
    paths = {}
    for step, group in (("blue", upstream.BLUE), ("quiet", HST), ("miri", upstream.MIRI)):
        paths |= {b: upstream.have(p, step, f"{b}.fits") for b in group}
    kernels = {b: upstream.have(p, "sharp", f"PSF/{b}_psf.fits") for b in LAYERS.infrared}
    psfs = {b: fits.getdata(path).astype("f4") for b, path in kernels.items()}

    def starless(b):
        # The sharpened HST bands no longer have a star profile that a blur can match.
        if b in HST:
            path = upstream.have(p, "stars", f"{b}.fits")
            return fits.getdata(path, "STARLESS").astype("f4")
        return read(source(p, "bands") / f"{b}.fits")[0]

    cat = catalog(p.data / upstream.GAIA)
    components.run(LAYERS, paths, cat, starless, psfs, p.work / "layers")


def native_light(folder, w, keep):
    """Star and dust light at native resolution. Detail comes from the sharp bands."""
    a = {b: read(folder / f"{b}.fits")[0] for b in (*HST, "F770W_sharp")}
    grain, unit = {}, {}
    for b, z in a.items():
        fine = z - color.blur(np.nan_to_num(z), 2)
        grain[b] = 1.4826 * float(np.nanmedian(np.abs(fine)))
        unit[b] = float(np.nanmedian(z))
    if keep:
        for b in HST:
            a[b] = luminance.grained(a[b], read(folder / f"{b}_grain.fits")[0], keep)
    both = sum(a[b] / unit[b] for b in HST)
    floor = 6 * sum(grain[b] / unit[b] for b in HST)
    rs = luminance.detail(both, WIDTH["hst"], floor, LAYERS.fwhm, PIX)
    floor = 6 * grain["F770W_sharp"]
    rd = luminance.detail(a["F770W_sharp"], WIDTH["miri"], floor, LAYERS.fwhm, PIX)
    star = color.up(w[:3].sum(0), both.shape) * rs
    return star, color.up(w[3], both.shape) * rd, [a[b] for b in HST]


def star_glow(folder, star):
    """Linear light and color of the foreground stars, which skip the component step."""
    notes = [json.loads((folder / f"{b}.json").read_text()) for b in HST]
    less = [read(folder / f"{b}.fits")[0][::3, ::3] for b in HST]
    planes = [read(folder / f"{b}_stars.fits")[0] for b in HST]
    glow = starlayer.star_light(planes, starlayer.star_scale(star[::3, ::3], less))
    return glow, starlayer.tint(star.shape, *notes)


def sky_view(image):
    """Turn a picture in array order into the true sky, rotated by 180 degrees.

    FITS rows run upward and picture rows run downward, so saving an array as it is
    gives a mirror image. Reversing the columns restores the handedness of the sky and
    keeps NGC 2207 on top. Reversing the rows instead gives the unrotated true sky.
    """
    return image[:, ::-1]


def compose(folder, fitted, mood, look):
    """The 16-bit picture in array order, and the measured constants behind it."""
    sat, keep, floor = look["sat"], look["keep"], look["floor"]
    w = components.lights(fitted, STRENGTH, SHARE)
    star, dust, hst = native_light(folder, w, keep)
    sky, ref = components.levels(w, SHARE)
    p = luminance.settings(split={"nuclei": NUCLEI}, finish={"toe": look["toe"]})
    dust = luminance.tame(dust)
    black, zeros, shown, warm = sky, None, star, dust
    if floor:
        soft = look["soft"]
        shown, one = luminance.faint(star, hst, ref, soft=soft)
        sharp = read(folder / "F770W_sharp.fits")[0]
        warm, two = luminance.faint(dust, [sharp], ref, soft=soft)
        zeros = {"star": one, "dust": two}
        warm = luminance.wisps(warm, ref, look["wisp"])
        shown = luminance.halo(shown, ref, look["fade"])
        # The floor keeps light below the sky level visible, so nothing is cut at black.
        shown, warm, black = shown + 0.6 * floor * ref, warm + 0.4 * floor * ref, 0.0
        del sharp
    del hst
    f = color.linear(luminance.chain(shown, warm, black, ref, p), "f4")
    y = np.maximum(shown, 0) + np.maximum(warm, 0)
    del shown, warm
    glow, rgb = star_glow(folder, star)
    d = color.fine_hue(w, star, dust, MOODS[mood])
    if floor:
        d = color.calm(d, star + dust, ref, look["hush"])
    del star, dust
    out = np.empty((*y.shape, 3), "uint16")
    for j in range(0, y.shape[0], 256):
        s = np.s_[j : j + 256]
        nebula = color.srgb(color.paint(f[s], d[s], y[s], max(sky, floor * ref), ref, sat))
        base = luminance.plain(y[s], black, ref, p)
        full = luminance.plain(y[s] + glow[s], black, ref, p)
        top = starlayer.star_display(full, base, rgb[s])
        out[s] = np.uint16(np.clip(starlayer.screen(nebula, top), 0, 1) * 65535 + 0.5)
    if look["dim"] != 1:
        out = luminance.dimmer(out, look["dim"])
    info = {"mood": mood, **look, "width": WIDTH, "zeros": zeros}
    return out, info | {"sky": float(sky), "ref": float(ref), "tone": p}


def export(image, dest, name):
    """The 16-bit master and one JPEG per screen shape."""
    cv2.imwrite(str(dest / f"{name}_5000x2812.png"), image[..., ::-1])
    small = Image.fromarray((image >> 8).astype("uint8"))
    for shape, ((x, y, w, h), size) in SCREENS.items():
        part = small.crop((x, y, x + w, y + h)).resize(size, Image.LANCZOS)
        part.save(dest / f"{name}_{shape}.jpg", quality=95, subsampling=0)


def picture(p, *extra):
    """Tone, color and stars, then the wallpaper files. Needs 2 GB and two minutes."""
    ap = argparse.ArgumentParser(prog="python -m targets ic2163 picture")
    ap.add_argument("--mood", default="gold", choices=list(MOODS))
    for name, (value, text) in LOOK.items():
        ap.add_argument(f"--{name}", type=float, default=value, help=text)
    look = vars(ap.parse_args(extra))
    mood = look.pop("mood")
    cv2.setNumThreads(4)
    out, info = compose(source(p, "bands"), source(p, "layers") / "components.fits", mood, look)
    out = np.ascontiguousarray(sky_view(out))
    dest = p.work / "picture"
    dest.mkdir(parents=True, exist_ok=True)
    export(out, dest, "wallpaper")
    info |= {"view": "true sky, rotated 180 degrees", "mean": float(out.mean() / 65535)}
    (dest / "settings.json").write_text(json.dumps(info, indent=2))
    print("mean", round(info["mean"], 4), "white px", int((out.min(2) > 64800).sum()), flush=True)


STEPS = (*upstream.STEPS, layers, picture)
