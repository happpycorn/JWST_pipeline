"""Join the wallpaper blocks in N159's order.

bands:   repaired, starless bands with rebuilt blue corners, plus the star planes
(then `ic2163_components` with --bands and --psfs)
render:  linear light -> tone chain -> color at fixed luminance -> stars on top

Fine detail comes from F555W + F814W and the deconvolved F770W, all starless.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from PIL import Image

from scripts import ic2163_starlayer as sl
from scripts import ic2163_tone as tone
from scripts import ic2163_wallpaper as wp
from scripts.ic2163_edges import RIM, cover, original
from scripts.ic2163_grid import read

HST = ("F555W", "F814W")
BLUE = ("F336W", "F439W")
MIRI = ("F770W", "F1130W", "F1500W")


def write(path, a, ref, unit, band, note):
    head = ref.to_header()
    head["BUNIT"], head["FILTER"], head["HISTORY"] = unit, band, note
    planes = [fits.PrimaryHDU(), fits.ImageHDU(a.astype("f4"), head, name="DISPLAY")]
    fits.HDUList(planes).writeto(path, checksum=True, overwrite=True)


def bands(wide, stars, hst, sharp, dest):
    """hst: folder with repaired F555W and F814W. sharp: deconvolved F770W file."""
    dest.mkdir(parents=True, exist_ok=True)
    names = json.loads((stars / "catalogue.json").read_text())
    kept = {}
    jobs = [(b, hst / f"{b}.fits", "hst") for b in HST] + [("F770W_sharp", sharp, "miri")]
    for name, path, kind in jobs:
        a, ref, unit = read(path)
        spots = sl.SPOTS if kind == "hst" else ()
        starless, layer, _, notes = sl.split(a, names, kind, spots)
        write(dest / f"{name}.fits", starless, ref, unit, name, "Starless.")
        write(dest / f"{name}_stars.fits", layer, ref, unit, name, "Foreground stars.")
        (dest / f"{name}.json").write_text(json.dumps(notes))
        kept[name] = starless
        print(name, "split", flush=True)
    for b in BLUE + MIRI:
        with fits.open(stars / f"{b}.fits") as h:
            a = h["STARLESS"].data.astype("f4")
        if b in BLUE:
            # The saved corners were estimated while the bleed trails were still there.
            sci, wht = original(b)
            a[~(np.isfinite(sci) & (wht > 0))] = np.nan
            a, share, _ = cover(a, kept["F555W"], kept["F814W"], RIM[b])
            print(b, "estimated share", round(float(share.mean()), 4), flush=True)
            unit = "1e-20 erg/(A s cm2)"
        else:
            unit = "MJy/sr"
        write(dest / f"{b}.fits", a, ref, unit, b, "Starless, edges repaired.")


def grained(folder, band, keep):
    """Denoised band plus its removed grain. Thin exposures, such as chip gaps, return
    less of it, so their coarser grain does not draw the outline of the mosaic."""
    a = read(folder / f"{band}.fits")[0]
    if not keep:
        return a
    g = read(folder / f"{band}_grain.fits")[0]
    local = np.sqrt(wp.blur(np.minimum(g**2, np.percentile(g**2, 99)), 12))
    usual = np.median(local[local > 0.2 * np.percentile(local, 90)])
    return a + keep * g * np.minimum(1, usual / np.maximum(local, 1e-9))


def light(folder, components, mean, width, keep=0.0):
    """keep: share of the noise removed by the denoiser that returns, from *_grain.fits."""
    w = wp.lights(components, mean)
    a = {b: read(folder / f"{b}.fits")[0] for b in (*HST, "F770W_sharp")}
    grain, unit = {}, {}
    for b, z in a.items():
        fine = z - wp.blur(np.nan_to_num(z), 2)
        grain[b] = 1.4826 * float(np.nanmedian(np.abs(fine)))
        unit[b] = float(np.nanmedian(z))
    if keep:
        for b in HST:
            a[b] = grained(folder, b, keep)
    both = sum(a[b] / unit[b] for b in HST)
    rs = wp.detail(both, width["hst"], 6 * sum(grain[b] / unit[b] for b in HST))
    rd = wp.detail(a["F770W_sharp"], width["miri"], 6 * grain["F770W_sharp"])
    shape = both.shape
    return w, wp.up(w[:3].sum(0), shape) * rs, wp.up(w[3], shape) * rd


def cells(a, n=8):
    """Median of n x n blocks, so stars and grain do not count."""
    h, w = a.shape[0] // n, a.shape[1] // n
    return np.nanmedian(a[: h * n, : w * n].reshape(h, n, w, n).swapaxes(1, 2).reshape(h, w, -1), 2)


def stack(parts, wide=12.0):
    """Sum of images. Their fine part is weighted by local noise, as in any deep stack."""
    if len(parts) == 1:
        return parts[0]
    broad = [wp.blur(a, wide) for a in parts]
    fine = [a - b for a, b in zip(parts, broad)]
    share = [np.median(np.abs(b)) for b in broad]  # Light of each band, for the scale.
    total = sum(share)
    fine = [f * total / s for f, s in zip(fine, share)]
    weight = []
    for f in fine:
        grain = f - wp.blur(f, 1.5)
        cap = 9 * wp.blur(np.minimum(grain**2, np.percentile(grain**2, 90)), 20)
        weight.append(1 / np.maximum(wp.blur(np.minimum(grain**2, cap), 20), 1e-9))
    return (sum(broad) + sum(w * f for w, f in zip(weight, fine)) / sum(weight)).astype("f4")


def soften(a, amount, sigma=1.6):
    """Turn down the pixel grain with a plain Gaussian. Anything that stands out over
    several pixels (stars, clusters, thin dust) is left alone."""
    fine = a - wp.blur(a, sigma)
    noise = np.sqrt(wp.blur(np.minimum(fine**2, np.percentile(fine**2, 97)), 20))
    found = wp.blur(a, 1.2) - wp.blur(a, 5)
    spread = 1.5 * np.sqrt(wp.blur(np.minimum(found**2, np.percentile(found**2, 95)), 40))
    real = (found > np.maximum(2.5 * spread, 0.3 * noise)).astype("f4")
    real = np.clip(1.5 * wp.blur(cv2.dilate(real, np.ones((5, 5), "u1")), 1.5), 0, 1)
    return a - amount * (1 - real) * fine


def faint(light, planes, ref, low=0.10, high=0.45, soft=0.0):
    """Replace the faint end of `light` with a signed sum of the measured bands.

    The component fit allows no negative light, so near the sky it turns noise into
    patches with black between them. The bands themselves fade smoothly. Their weights
    come from the range where both are good (low to 1.5 high, in units of ref) and their
    zero is the darkest wide area. Returns the new light and the weights.
    """
    small = [wp.blur(cells(a).astype("f4"), 4) for a in planes]
    zero = [float(np.percentile(a, 2)) for a in small]
    goal = wp.blur(cells(light).astype("f4"), 4) / ref
    use = (goal > low) & (goal < 1.5 * high)
    x = np.stack([(a - z)[use] for a, z in zip(small, zero)], 1)
    gain = np.linalg.lstsq(x, goal[use], rcond=None)[0]
    if (gain < 0).any():  # Two similar bands can trade light. Then use their plain sum.
        x = x.sum(1)
        gain = np.full(len(planes), float(x @ goal[use] / (x @ x)))
    parts = [(g * (a - z)).astype("f4") for g, a, z in zip(gain, planes, zero)]
    signed = stack(parts)
    if soft:
        signed = soften(signed, soft)
    # Compact sources keep their own light, also where their surroundings are dark.
    t = wp.step(np.maximum(wp.blur(signed, 12), 0.5 * wp.blur(light, 3) / ref), low, high)
    return t * light + (1 - t) * signed * ref, [zero, [float(g) for g in gain]]


def wisps(dust, ref, gain, knee=0.05):
    """Brighten faint dust, by 1 + gain at zero light and by nothing on the arms."""
    level = np.maximum(wp.blur(dust, 4), 0) / ref
    return dust * (1 + gain * np.exp(-level / knee))


def halo(star, ref, gain, knee=0.10, sigma=16.0):
    """Slow the fade of the outer starlight. Only the broad level is raised, so grain
    keeps its size, and the sky itself stays where it is."""
    level = np.maximum(wp.blur(np.clip(star / ref, -0.2, 0.6), sigma), 0)
    return star + ref * level * gain * np.exp(-level / knee)


def calm(d, light, ref, share=0.7, low=0.10, high=0.40, sigma=45.0, n=8):
    """Move the hue of smooth faint areas toward the mean of their surroundings.

    The component fit is uncertain there and leaves blue and orange patches. Arms, and
    anything that stands out from its surroundings (galaxies, stars, dust filaments),
    keep their own hue and do not color the faint areas around them.
    """
    broad = wp.blur(light, 20) / ref
    local = np.maximum(wp.blur(light, 2.5) / ref - 1.15 * broad - 0.02, 0)
    level = broad + 6 * cv2.dilate(local.astype("f4"), np.ones((9, 9), "u1"))
    t = 1 - share * (1 - wp.step(wp.blur(level, 3), low, high)).astype("f4")
    size = (d.shape[1] // n, d.shape[0] // n)
    small = lambda a: cv2.resize(a, size, interpolation=cv2.INTER_AREA)
    use = small(1 - t) + 1e-3
    mass = wp.blur(use, sigma / n)
    for k in range(3):
        wide = wp.blur(small(d[..., k] * (1 - t)) + 1e-3 * small(d[..., k]), sigma / n) / mass
        d[..., k] = t * d[..., k] + (1 - t) * wp.up(wide.astype("f4"), t.shape)
    return d


def plain(y, sky, ref, p):
    """Point curves of the tone chain alone: GHS and finish."""
    z = np.maximum(tone.ghs(np.maximum(y - sky, 0) / ref, p["ghs"]), 0)
    return np.clip(tone.finish(z, p["finish"]), 0, 1)


def tame(dust, knee=6.0, power=0.75, sigma=14.0):
    """Lower only the broad light of the brightest dust knots, so their inside shows."""
    base = np.maximum(wp.blur(dust, sigma), 1e-3)
    return dust * (1 + (base / knee) ** 2) ** (-power / 2)


def dimmer(image, power=1.2):
    """Darker 16-bit variant: a power curve on brightness, the same factor on R, G and B."""
    out = np.empty_like(image)
    for j in range(0, len(image), 256):
        z = wp.linear(image[j : j + 256] / 65535)
        y = np.maximum(z @ wp.LUMA, 1e-7)
        z *= (wp.linear(wp.srgb(y) ** power) / y)[..., None]
        out[j : j + 256] = np.uint16(np.clip(wp.srgb(z), 0, 1) * 65535 + 0.5)
    return out


# Screen shapes: crop (left, top, width, height) of the 5000 x 2812 master, then size.
SCREENS = {
    "16x9_3840x2160": ((0, 0, 5000, 2812), (3840, 2160)),
    "16x10_3840x2400": ((0, 0, 4499, 2812), (3840, 2400)),
    "21x9_5120x2160": ((0, 150, 5000, 2109), (5120, 2160)),
}


def export(image, dest, name):
    """Write the 16-bit master and one JPEG per screen shape."""
    dest.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest / f"{name}_5000x2812.png"), image[..., ::-1])
    small = Image.fromarray((image >> 8).astype("uint8"))
    for shape, ((x, y, w, h), size) in SCREENS.items():
        part = small.crop((x, y, x + w, y + h)).resize(size, Image.LANCZOS)
        part.save(dest / f"{name}_{shape}.jpg", quality=95, subsampling=0)


def sky_view(image):
    """Turn a picture in array order into the true sky, rotated by 180 degrees.

    FITS rows run upward and picture rows run downward, so saving an array as it is
    gives a mirror image. Reversing the columns restores the handedness of the sky and
    keeps NGC 2207 on top. Reversing the rows instead gives the unrotated true sky.
    """
    return image[:, ::-1]


def render(
    folder, components, mean, dest, width, mood, strength, sat, toe=0.6, keep=0.0, floor=0.0, wisp=0.0, fade=0.0, hush=0.7, soft=0.0, dim=1.0, **changes
):
    cv2.setNumThreads(4)
    dest.mkdir(parents=True, exist_ok=True)
    w, star, dust = light(folder, components, np.load(mean)["mean"], width, keep)
    sky, ref, _ = wp.scale(w)
    p = tone.settings(strength, finish={"toe": toe}, **changes)
    dust = tame(dust)
    black, zeros = sky, None
    shown, warm = star, dust
    if floor:
        hst = [grained(folder, b, keep) for b in HST]
        shown, one = faint(star, hst, ref, soft=soft)
        warm, two = faint(dust, [read(folder / "F770W_sharp.fits")[0]], ref, soft=soft)
        zeros = {"star": one, "dust": two}
        warm = wisps(warm, ref, wisp)
        shown = halo(shown, ref, fade)
        # The floor keeps light below the sky level visible, so nothing is cut at black.
        shown, warm, black = shown + 0.6 * floor * ref, warm + 0.4 * floor * ref, 0.0
        del hst
    v = tone.chain(shown, warm, black, ref, p)
    f = tone.linear(v).astype("f4")
    y = np.maximum(shown, 0) + np.maximum(warm, 0)
    del shown, warm
    notes = [json.loads((folder / f"{b}.json").read_text()) for b in HST]
    less = [read(folder / f"{b}.fits")[0][::3, ::3] for b in HST]
    layers = [read(folder / f"{b}_stars.fits")[0] for b in HST]
    glow = sl.star_light(layers, sl.star_scale(star[::3, ::3], less))
    d = wp.fine_hue(w, star, dust, wp.MOODS[mood])
    if floor:
        d = calm(d, star + dust, ref, hush)
    del layers, less, star, dust
    rgb = sl.tint(y.shape, *notes)
    out = np.empty((*y.shape, 3), "uint16")
    for j in range(0, y.shape[0], 256):
        s = np.s_[j : j + 256]
        sky_part = wp.srgb(wp.paint(f[s], d[s], y[s], max(sky, floor * ref), ref, sat))
        full, base = plain(y[s] + glow[s], black, ref, p), plain(y[s], black, ref, p)
        top = sl.star_display(full, base, rgb[s])
        out[s] = np.uint16(np.clip(sl.screen(sky_part, top), 0, 1) * 65535 + 0.5)
    if dim != 1:
        out = dimmer(out, dim)
    out = np.ascontiguousarray(sky_view(out))
    Image.fromarray((out >> 8).astype("uint8")).save(dest / f"full.png")
    np.save(dest / f"full.npy", out)
    info = {"mood": mood, "strength": strength, "sat": sat, "keep": keep, "floor": floor, "wisp": wisp, "fade": fade, "hush": hush, "soft": soft, "dim": dim, "zeros": zeros, "sky": float(sky), "ref": float(ref)}
    info |= {"view": "true sky, rotated 180 degrees"}
    info |= {"width": width, "tone": p, "mean": float(out.mean() / 65535)}
    (dest / f"full.json").write_text(json.dumps(info, indent=2))
    print("mean", round(info["mean"], 4), "white px", int((out.min(2) > 64800).sum()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="step", required=True)
    a = sub.add_parser("bands")
    for k in ("wide", "stars", "hst", "sharp", "dest"):
        a.add_argument(k, type=Path)
    b = sub.add_parser("render")
    for k in ("folder", "components", "mean", "dest"):
        b.add_argument(k, type=Path)
    b.add_argument("--width-hst", type=float, default=0.21)
    b.add_argument("--width-miri", type=float, default=0.229)
    b.add_argument("--mood", default="gold", choices=list(wp.MOODS))
    b.add_argument("--strength", default="medium", choices=list(tone.STRENGTHS))
    b.add_argument("--toe", type=float, default=0.6, help="how far the last curve lowers the sky")
    b.add_argument("--keep", type=float, default=0.0, help="share of the removed grain to return")
    b.add_argument("--floor", type=float, default=0.0, help="light under the sky, in units of ref")
    b.add_argument("--wisp", type=float, default=0.0, help="extra gain of faint dust, needs --floor")
    b.add_argument("--fade", type=float, default=0.0, help="slower fade of outer light, needs --floor")
    b.add_argument("--hush", type=float, default=0.7, help="how far faint hue moves to its local mean")
    b.add_argument("--soft", type=float, default=0.0, help="share of faint pixel grain to smooth away")
    b.add_argument("--dim", type=float, default=1.0, help="power on the final brightness, above 1 is darker")
    b.add_argument("--sat", type=float, default=1.05)
    n = vars(p.parse_args())
    if n.pop("step") == "bands":
        bands(**n)
    else:
        n["width"] = {"hst": n.pop("width_hst"), "miri": n.pop("width_miri")}
        render(**n)
