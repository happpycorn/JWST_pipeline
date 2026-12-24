"""Color the wallpaper from the component layers with native-resolution detail.

Every place uses the same fixed mixture of four lights, so colors flow into each
other. Hue comes from the smoothed layers. Brightness takes its fine detail from
F555W + F814W for starlight and F770W for dust, as a ratio to the matched blur.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from PIL import Image

from scripts.ic2163_components import FWHM, PIXEL, paths

LUMA = np.array([0.2126, 0.7152, 0.0722])
LAYERS = ("YOUNG", "DISK", "OLD", "DUST", "EXCESS15")
# Typical strength of each layer over the galaxies, in the units of components.fits.
SHARE = {"YOUNG": 0.52, "DISK": 0.75, "OLD": 1.0, "DUST": 0.80}
# sRGB colors of young stars, disk, old stars and dust.
MOODS = {
    "base": [(0.20, 0.52, 1), (0.50, 0.68, 0.98), (1, 0.86, 0.60), (0.98, 0.48, 0.26)],
    "warm": [(0.26, 0.56, 1), (0.58, 0.74, 0.98), (1, 0.87, 0.62), (1, 0.58, 0.24)],
    "dusk": [(0.24, 0.50, 1), (0.62, 0.62, 0.98), (1, 0.84, 0.62), (1, 0.46, 0.36)],
    "gold": [(0.16, 0.58, 1), (0.42, 0.76, 0.94), (1, 0.85, 0.54), (0.97, 0.50, 0.27)],
    "cool": [(0.16, 0.58, 1), (0.42, 0.76, 0.94), (1, 0.88, 0.66), (0.96, 0.54, 0.32)],
}


def blur(a, sigma):
    return cv2.GaussianBlur(np.asarray(a, "f4"), (0, 0), sigma)


def linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def srgb(z):
    return np.where(z <= 0.0031308, 12.92 * z, 1.055 * np.maximum(z, 1e-9) ** (1 / 2.4) - 0.055)


def step(y, a, b):
    t = np.clip((y - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def up(a, shape):
    return cv2.resize(a.astype("f4"), shape[::-1], interpolation=cv2.INTER_LINEAR)


def detail(a, width, floor, top=6.0):
    """Native light over the same light at the component resolution. Gaps give 1."""
    ok = np.isfinite(a)
    sigma = np.sqrt(FWHM**2 - width**2) / 2.355 / PIXEL
    mass = blur(ok, sigma)
    soft = blur(np.where(ok, a, 0), sigma) / np.maximum(mass, 0.05)
    ratio = (np.where(ok, a, soft) + floor) / np.maximum(soft + floor, 0.3 * floor)
    return np.clip(np.where(mass > 0.3, ratio, 1), 0.05, top).astype("f4")


def lights(folder, mean):
    with fits.open(folder / "components.fits") as h:
        z = {k: np.maximum(np.nan_to_num(h[k].data), 0) / m for k, m in zip(LAYERS, mean)}
    dust = z["DUST"] + 0.16 * z["EXCESS15"]
    rows = [z["YOUNG"], z["DISK"], z["OLD"], dust]
    return np.stack([s * r for s, r in zip(SHARE.values(), rows)]).astype("f4")


def scale(w):
    """Brightness constants, fixed on the smooth layers so detail cannot move them."""
    y = w.sum(0)
    seen = w[0] / 0.52 + w[1] / 0.75 + w[2] > 1.5
    sky, ref = 0.8 * np.percentile(y, 3), np.median(y[seen])
    return sky, ref, np.percentile(np.maximum(y - sky, 0), 99.9)


def tone(y, sky, ref, top):
    z = np.maximum(y - sky, 0)
    f = 1.12 * np.clip(np.arcsinh(5 * z / ref) / np.arcsinh(5 * top / ref), 0, 1.3) ** 1.9
    return np.where(f > 0.7, 0.7 + 0.3 * np.tanh((f - 0.7) / 0.3), f).astype("f4")


def hue(w, colors, sigma=4.0, big=0.4):
    """Mix in proportion. Part of the weight comes from a wide neighborhood."""
    a, b = (np.stack([blur(z, s) for z in w]) for s in (sigma, 7 * sigma))
    a /= np.maximum(a.sum(0), 1e-3)
    b /= np.maximum(b.sum(0), 1e-3)
    m = (1 - big) * a + big * b
    c = linear(colors)
    c /= (c @ LUMA)[:, None]
    q = np.tensordot(m, c, (0, 0))
    y = q @ LUMA
    q[y < 1e-3], y[y < 1e-3] = 1, 1
    return (q / y[..., None] - 1).astype("f4")


def fine_hue(w, star, dust, colors, share=(0.55, 0.25, 0.20), brown=0.9, limit=0.8):
    """Hue at native resolution, so dust filaments and clusters keep their own color.

    star, dust: native light. share: weight of the fine, middle and wide mixtures.
    brown: how far light lost to a dust lane turns toward the dust color. The same rule
    holds for every pixel. Returns chroma per unit luminance, like hue().
    """
    shape = star.shape
    base = up(w[:3].sum(0), shape)
    rs = star / np.maximum(base, 1e-3)
    lost = np.clip(np.log(np.maximum(blur(star, 24), 1e-3) / np.maximum(blur(star, 1.2), 1e-3)), 0, limit)
    warm = dust * (1 + brown * lost) + brown * lost * np.minimum(star, dust)
    rows = [up(z, shape) * rs for z in w[:3]] + [warm]
    total = sum(rows)
    grids = []
    for sigma in (1.3, 8.0, 56.0):
        q = 1 if sigma < 4 else 4 if sigma < 30 else 16
        size = (shape[0] // q, shape[1] // q)
        cut = lambda z: z if q == 1 else cv2.resize(z, size[::-1], interpolation=cv2.INTER_AREA)
        low = np.maximum(blur(cut(total), sigma / q), 1e-3)
        grids.append([blur(cut(z), sigma / q) / low for z in rows])
    c = linear(colors).astype("f4")
    c /= (c @ LUMA)[:, None]
    out = np.zeros((*shape, 3), "f4")
    for k in range(len(rows)):
        m = sum(s * (g[k] if g[k].shape == shape else up(g[k], shape)) for s, g in zip(share, grids))
        out += m[..., None] * c[k].astype("f4")
    y = np.maximum(out @ LUMA.astype("f4"), 1e-3)
    return out / y[..., None] - 1


def paint(f, d, y, sky, ref, sat=1.05, ease=0.30):
    """Add chroma at fixed luminance, easing off in the dark, highlights and gamut edge.

    ease: light over sky, in units of ref, where the chroma of dark areas is complete.
    """
    v = srgb(f)
    k = sat * np.clip(np.maximum(y - sky, 0) / (ease * ref), 0, 1)
    k *= (1 + 0.2 * step(v, 0.1, 0.3) * (1 - step(v, 0.5, 0.8))) * (1 - 0.45 * step(v, 0.7, 1.0))
    d = d * k[..., None]
    room = np.minimum(1 / np.maximum(-d.min(2), 1e-6), (1 - f) / np.maximum(d.max(2) * f, 1e-6))
    d *= (1 / (1 + (1 / np.maximum(room, 1e-3)) ** 4) ** 0.25)[..., None]
    return np.clip(f[..., None] * (1 + d), 0, 1)


def main(wide, components, mean, dest, moods):
    cv2.setNumThreads(4)
    dest.mkdir(parents=True, exist_ok=True)
    info = json.loads((components / "components.json").read_text())
    w = lights(components, np.load(mean)["mean"])
    sky, ref, top = scale(w)
    native, where = {}, paths(wide)
    for b in ("F555W", "F814W", "F770W"):
        with fits.open(where[b]) as h:
            hdu = next(x for x in h if x.data is not None and x.data.ndim == 2)
            native[b] = hdu.data.astype("f4")
    shape = native["F770W"].shape
    width = {b: info["bands"][b]["fwhm_in"] if "bands" in info else None for b in native}
    default = {"F555W": 0.21, "F814W": 0.21, "F770W": 0.275}
    width = {b: v or default[b] for b, v in width.items()}
    grain = {}
    for b, a in native.items():
        fine = a - blur(np.nan_to_num(a), 2)
        grain[b] = 1.4826 * float(np.nanmedian(np.abs(fine)))
    stars = native["F555W"] / np.nanmedian(native["F555W"]) + native["F814W"] / np.nanmedian(
        native["F814W"]
    )
    floor = 6 * (
        grain["F555W"] / np.nanmedian(native["F555W"])
        + grain["F814W"] / np.nanmedian(native["F814W"])
    )
    rs = detail(stars, max(width["F555W"], width["F814W"]), floor)
    rd = detail(native["F770W"], width["F770W"], 6 * grain["F770W"])
    del native, stars
    star, dust = up(w[:3].sum(0), shape) * rs, up(w[3], shape) * rd
    y = star + dust
    head = fits.Header({"SKY": float(sky), "REF": float(ref), "TOP": float(top)})
    head["HISTORY"] = "Linear display luminance before stretch. STAR + DUST is the total."
    fits.HDUList(
        [
            fits.PrimaryHDU(header=head),
            fits.ImageHDU(star.astype("f4"), name="STAR"),
            fits.ImageHDU(dust.astype("f4"), name="DUST"),
        ]
    ).writeto(dest / "linear.fits", overwrite=True)
    f = tone(y, sky, ref, top)
    for name in moods:
        d = np.dstack([up(p, shape) for p in hue(w, MOODS[name]).transpose(2, 0, 1)])
        out = paint(f, d, y, sky, ref)
        print(name, "max luminance error", float(np.abs(out @ LUMA - f).max()), flush=True)
        Image.fromarray(np.uint8(255 * srgb(out) + 0.5)).save(dest / f"{name}.png")
    Image.fromarray(np.uint8(255 * srgb(f) + 0.5)).save(dest / "luminance.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wide", type=Path)
    p.add_argument("components", type=Path)
    p.add_argument("mean", type=Path, help="npz with the typical layer strengths")
    p.add_argument("dest", type=Path)
    p.add_argument("--moods", nargs="+", default=list(MOODS), choices=list(MOODS))
    main(**vars(p.parse_args()))
