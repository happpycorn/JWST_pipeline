"""Luminance and colour of a starless nebula, in the order of N159 51B and 53D.

adaptive denoise, GHS, large-scale HDR, circular local equalisation, dark clouds, wavelets
and curve, faint lift, then broad colour ratios on the fixed luminance.

SETTINGS holds the L483 version 11 levels, with the N159 number beside each change. A new
target overrides what its sky and contrast need.
"""

import json

import cv2 as cv
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from .native import kernel

SETTINGS = {
    "threads": 5,
    # --- adaptive denoise (light.denoise_piece) ---
    "noise_sky": None,  # None: measured on this image (N159 .00535)
    "noise_ratio": None,  # None: measured (N159 .876)
    "noise_relative": 0.005,
    "denoise": [0.45, 0.35, 0.20, 0.10],  # N159 .97 .97 .84 .54
    "denoise_scale": [None, 1.0, 0.60, 0.36],
    # --- detail of a sharper band for the luminance; amount 0 switches it off ---
    "sharp": {"amount": 1.6, "match": 1.4, "window": 10, "noise": 1.7, "power": 3.5, "limit": 0.12},
    # --- GHS (process.ghs) ---
    "ghs": {
        "b": -0.835,
        "slope": 6.0,
        "sym": 0.157,
        "black": -0.030,
        "white": 180.0,
    },  # N159 slope 3.25, white 84
    "shoulder": 0.92,  # start of a highlight rolloff for a low ghs.white; trial 08 used .90
    "black_protect": 0.006,
    # --- display chain (light.display) ---
    "hdr": {"levels": 7, "amount": 0.10, "knee": 0.355, "soft": 0.06},
    "lhe": {"radius": 300, "clip": 1.8, "amount": 0.12},
    "dark": {"amount": 0.060, "scale": 0.19, "floor": 0.10, "smooth": 2.70, "small": 2, "large": 8},
    "wave": {
        "amount": 1.0,
        "gain": [0.33, 0.55, 0.60, 0.45],
        "noise": [0.004, 0.004, 0.003, 0.003],
        "limit": 0.08,
    },
    "curve": [0.008, 0.948, 0.064],
    "lift": {
        "amount": 0.045,
        "centre": 0.139,
        "width": 0.54,
        "sigma": [84, 252],
    },  # N159 amount .064
    # Lowers the glow around the protostar and keeps its bright point; "start" None switches it off.
    "highlight": {"start": 0.56, "top": 0.95, "to": 0.90, "slope": 1.8},
    "ceiling": 0.97,  # highest channel value that colour may reach
    # --- chroma (15/32/33) ---
    "chroma_sigma": 54,
    # N159 has only the wide blur. In cloud brighter than "sky" the colour follows the filaments.
    "chroma_fine": {"amount": 0.75, "sigma": 1.6, "sky": 0.10, "cloud": 0.35, "core": [5, 20]},
    "chroma_gain": 1.20,  # N159 1.03
    "chroma_stretch": [0.042, 0.925, 0.253, 2.45, 0.079],
}


LUMA = np.array([0.39, 0.43, 0.18], "f")


def merge(base, extra):
    """Overlay changed settings on the defaults. Unknown names are an error."""
    out = json.loads(json.dumps(base))
    for key, value in extra.items():
        if key not in out:
            raise KeyError(f"unknown setting: {key}")
        out[key] = merge(out[key], value) if isinstance(out[key], dict) else value
    return out


def lum(x):
    return LUMA[0] * x[0] + LUMA[1] * x[1] + LUMA[2] * x[2]


def fill(x, good):
    """Smooth pull-push fill of gaps and of the area past the edge; observed pixels stay exact.

    Weighted pyramid as in N159 display.smooth, so filters never see a hole or a step.
    """
    if good.all():
        return x.astype("f")
    weight = good.astype("f")
    levels = [(np.where(good, x, 0).astype("f"), weight)]
    while min(levels[-1][0].shape) > 8:
        value, weight = levels[-1]
        total = cv.pyrDown(weight)
        value = cv.pyrDown(value * weight) / np.maximum(total, 1e-6)
        levels.append((value, np.minimum(total * 4, 1)))
    value, weight = levels.pop()
    out = np.where(weight > 0, value, value[weight > 0].mean()).astype("f")
    for value, weight in levels[::-1]:
        out = cv.pyrUp(out, dstsize=value.shape[::-1]) * (1 - weight) + value * weight
    return out


# ------------------------------------------------------------------- filters
def blur(y, s):
    n = 2 ** int(np.floor(np.log2(s / 2.8))) if s > 4 else 1
    if n == 1:
        return cv.GaussianBlur(y, (0, 0), s)
    h, w = y.shape
    v = cv.resize(y, ((w + n - 1) // n, (h + n - 1) // n), interpolation=cv.INTER_AREA)
    return cv.resize(cv.GaussianBlur(v, (0, 0), s / n), (w, h), interpolation=cv.INTER_CUBIC)


def low(v, r, threads=5):
    a = np.ascontiguousarray(v, "f")
    if min(a.shape) <= 2 * r:
        raise ValueError(f"image {a.shape} is too small for spline step {r}")
    out = np.empty_like(a)
    kernel("tone", "spline")(a.reshape(-1), out.reshape(-1), *a.shape, r, threads)
    return out


def mult(v, levels):
    for i in range(levels):
        v = low(v, 1 << i)
    return v


def disc(x, s):
    r = s["lhe"]["radius"]
    a = np.ascontiguousarray(x, "f")
    p = cv.copyMakeBorder(
        np.uint16(np.clip(a, 0, 1) * 1023 + 0.5), r, r, r, r, cv.BORDER_REFLECT_101
    )
    out = np.empty_like(a)
    k, run = s["lhe"], kernel("tone", "disc")
    size = (*a.shape, r, k["clip"], k["amount"], s["threads"])
    run(p.reshape(-1), a.reshape(-1), out.reshape(-1), *size)
    return out


def strips(x, op, extra=192):
    a = np.empty_like(x)
    for k in range(0, len(x), 768):
        e, t = min(k + 768, len(x)), max(k - extra, 0)
        a[k:e] = op(x[t : min(e + extra, len(x))])[k - t : e - t]
    return a


# ---------------------------------------------------------------- tone chain
def noise(y, good):
    """Sky noise of the first two spline octaves, over the fainter half of the picture.

    N159 .00535 is the second octave of its native grid and .876 the ratio of the
    first to the second (light.estimate).
    """
    v = low(y, 1)
    w = low(v, 2)
    ref = blur(y, 14)[::3, ::3]
    pick = good[::3, ::3]
    pick = pick & (ref < np.median(ref[pick]))
    sigma = [float(1.4826 * np.median(abs((a - b)[::3, ::3][pick]))) for a, b in ((y, v), (v, w))]
    return sigma[1], float(np.clip(sigma[0] / sigma[1], 0.35, 2))


def denoise_piece(x, s):
    sky, ratio = s["noise_sky"], s["noise_ratio"]
    v = low(x, 1)
    ref = blur(x, 14).clip(min=0)
    prior = np.hypot(sky, s["noise_relative"] * ref).astype("f")
    local = blur(abs(x - v), 16) * (1.2533 / ratio)
    level = prior * (1 + 0.24 * np.tanh((local / prior - 1) * 1.5))
    y = x.copy()
    for j, (scale, amount) in enumerate(zip(s["denoise_scale"], s["denoise"])):
        scale = ratio if scale is None else scale
        if j:
            v = low(x, 1 << j)
        detail = x - v
        square = detail * detail
        strength = blur(square, 2.6 * (1 << j)) + 0.10 * square
        r = strength / (level * scale) ** 2
        y -= detail * amount / (1 + (r / 3.3) ** 2)
        x = v
    return y


def sharpen(y, ref, k):
    """Detail of y that only the sharper band resolves, with the noise of that band held back.

    The slope of y on ref comes from the scales both resolve (local regression), so ref adds
    nothing where the two disagree. A Wiener factor then removes what its own noise explains.
    """
    g = lambda x, r: cv.GaussianBlur(x, (0, 0), r)
    low_ref = g(ref, k["match"])
    a, b = y - g(y, 4), low_ref - g(low_ref, 4)
    w = k["window"]
    cov, va, vb = g(a * b, w), g(a * a, w), g(b * b, w)
    agree = np.clip(cov, 0, None) ** 2 / np.maximum(va * vb, 1e-20)
    slope = np.clip(cov, 0, None) / np.maximum(vb, 1e-12)
    out = np.zeros_like(y)
    mid = g(ref, 0.7)
    fine = g(abs(ref - mid), w) * 1.2533
    white = np.random.default_rng(0).standard_normal((512, 512)).astype("f4")
    ratio = float((g(white, 0.7) - g(white, k["match"])).std() / (white - g(white, 0.7)).std())
    for d, share in ((ref - mid, 1.0), (mid - low_ref, ratio)):  # each on its own noise
        power = g(d * d, k["power"])
        noise = (k["noise"] * share * fine) ** 2
        out += d * np.clip(1 - noise / np.maximum(power, 1e-20), 0, 1)
    # The slope is set by the bright side of an edge, so it shrinks with y on the dark side.
    near = np.maximum(g(y, 3), 1e-3)
    out *= (
        k["amount"]
        * np.sqrt(agree)
        * slope
        * np.clip(near / np.maximum(g(near, w), 1e-3), 0, 1) ** 2
    )
    top = k["limit"] * near
    return top * np.tanh(out / top)


def ghs(y, b, slope, sym, black, white):
    def f(x):
        r = x - sym
        return -np.sign(r) * np.expm1((1 + 1 / b) * np.log1p((-b * slope) * np.abs(r)))

    return ((f(y) - f(black)) / (f(white) - f(black))).astype("f")


def shoulder(x, top):
    """Roll values above top off toward 1, so the protostar brightens without clipping."""
    room = 1 - top
    return np.where(x > top, 1 - room * np.exp(-(np.maximum(x, top) - top) / room), x).astype("f")


def highlight(y, k):
    """Smooth curve from (start, start) to (top, to): shallow in the glow, steep at the bright point."""
    a, b, c, m = k["start"], k["top"], k["to"], k["slope"]
    h = b - a
    t = np.clip((y - a) / h, 0, 1)
    u = t * t * (3 - 2 * t)
    out = (1 - u) * a + u * c + h * (t * (1 - t) ** 2 - m * t * t * (1 - t))
    above = c + (1 - c) * (1 - np.exp(-m * np.maximum(y - b, 0) / (1 - c)))
    return np.where(y <= a, y, np.where(y < b, out, above)).astype("f")


def waves(y, s):
    k = s["wave"]
    v = low(y, 1)
    out = y.copy()
    for j, g in enumerate(k["gain"]):
        base = low(v, 2 << j)
        q = v - base
        snr = blur(q * q, 1.6 * (2 << j))
        out += g * k["limit"] * np.tanh(q / k["limit"]) * (snr / (snr + k["noise"][j] ** 2))
        v = base
    # Faint sky takes none of it, and a shadow never loses more than half its light.
    change = k["amount"] * (out - y) * np.clip((y - 0.04) / 0.10, 0, 1)
    floor = np.maximum(0.5 * y, 1e-6)
    y = y + np.where(change < 0, -floor * np.tanh(-change / floor), change)
    a, c, d = s["curve"]
    return a + c * y + d * y * (1 - y) * (2 * y - 1)


def display(y, s, report=lambda *a: None):
    x = ghs(y, **s["ghs"])
    if s["shoulder"] is not None:
        x = shoulder(x, s["shoulder"])
    p = s["black_protect"]
    if x.min() < 0.001:
        mask = x < p
        x[mask] = p * np.exp((x[mask] - p) / p)
    report("GHS", x)
    k = s["hdr"]
    x -= k["amount"] * k["soft"] * np.logaddexp(0.0, (mult(x, k["levels"]) - k["knee"]) / k["soft"])
    report("HDR", x)
    x = disc(x, s)
    report("LHE", x)
    k = s["dark"]
    v = cv.GaussianBlur(
        np.maximum(mult(x, k["large"]) - mult(x, k["small"]), 0), (0, 0), k["smooth"]
    )
    x -= k["amount"] * np.tanh(v / k["scale"]) * x * x / (x * x + k["floor"] ** 2)
    report("dark clouds", x)
    x = strips(x, lambda t: waves(t, s))
    report("wavelets", x)
    return x


def field(y, s):
    H, W = y.shape
    x = cv.resize(y, (W // 4, H // 4), interpolation=cv.INTER_AREA)
    a, b = s["lift"]["sigma"]
    return cv.resize(
        0.7 * blur(x, a / 4) + 0.3 * blur(x, b / 4), (W, H), interpolation=cv.INTER_CUBIC
    )


def lift(y, b, d, s):
    k = s["lift"]
    b = np.maximum(b, 1e-6)
    room = np.maximum(y, 0)
    m = room / np.maximum(1, -d.min(0) / 0.995)
    m = np.minimum(m * 1.025, room / np.maximum(1e-5, -d.min(0) / 0.995))
    hi = np.minimum(y + m * d.max(0), y + 0.999 * (1 - y))
    add = k["amount"] * np.exp(-0.5 * (np.log(b / k["centre"]) / k["width"]) ** 2)
    add *= 1 / (1 + ((0.33 * b + 0.016) / np.maximum(y, 1e-8)) ** 4)
    return y + add * np.clip((1 - hi) / 0.18, 0, 1)


# -------------------------------------------------------------------- chroma
def chroma(rgb, s):
    """RGB/Y - 1 of one continuous mix, at 1/8 size: fixed stretch, wide blur, zero luminance."""
    a, c, d, e, f = s["chroma_stretch"]
    H, W = rgb.shape[1:]
    small = np.stack(
        [cv.resize(x, (-(-W // 8), -(-H // 8)), interpolation=cv.INTER_AREA) for x in rgb]
    )
    z = a + c * np.tanh(d * np.arcsinh(e * 0.5 * (small + np.hypot(small, f))))
    ratio = z / np.maximum(lum(z), 1e-6) - 1
    ratio = (
        np.stack([cv.GaussianBlur(x, (0, 0), s["chroma_sigma"] / 8) for x in ratio])
        * s["chroma_gain"]
    )
    return (ratio - lum(ratio)).astype("f")


def fine_chroma(rgb, broad, y, s):
    """Replace the wide colour by the colour at filament scale where the cloud is bright enough."""
    a, c, d, e, f = s["chroma_stretch"]
    k = s["chroma_fine"]
    z = np.stack([cv.GaussianBlur(x, (0, 0), k["sigma"]) for x in rgb])
    z = a + c * np.tanh(d * np.arcsinh(e * 0.5 * (z + np.hypot(z, f))))
    z /= np.maximum(lum(z), 1e-6)
    z = (z - 1) * s["chroma_gain"]
    ramp = lambda v, lo, hi: (lambda t: t * t * (3 - 2 * t))(np.clip((v - lo) / (hi - lo), 0, 1))
    near = cv.GaussianBlur(y, (0, 0), 6)
    # Neither the faint sky nor the glow at the protostar takes it.
    t = ramp(near, k["sky"], k["cloud"]) * (1 - ramp(near, *k["core"]))
    out = broad + k["amount"] * t * (z - broad)
    return (out - lum(out)).astype("f")


def enlarge(small, shape):
    return np.stack([cv.resize(x, shape[::-1], interpolation=cv.INTER_CUBIC) for x in small])


def combine(y, r, ceiling=1.0):
    """53D: exact luminance y, chroma r, less chroma only where a channel would clip."""
    strength = np.minimum(y, np.maximum(ceiling - y, 0) / np.maximum(r.max(0), 1e-7))
    strength = np.minimum(strength, y / np.maximum(-r.min(0), 1e-7))
    return np.clip(y + strength * r, 0, 1).astype("f")


def linear(y, r):
    return y + r * (np.maximum(y, 0) / np.maximum(1, -r.min(0) / 0.995))


def finish(rgb, good, settings=None, detail=None, report=lambda *a: None):
    """Turn three linear mixes into a stretched picture.

    `rgb` may hold NaN inside `good`. Those gaps are filled from their rim. `detail` is a
    sharper band on the same grid. Returns the picture, the linear picture before any
    stretch, the settings with the measured noise, and the luminance error.
    """
    s = merge(SETTINGS, settings or {})
    cv.setNumThreads(s["threads"])
    seen = np.isfinite(rgb).all(0) & good
    for x in rgb:
        x[:] = fill(x, seen)
    y = lum(rgb).astype("f")
    report("Y", y)
    tint = enlarge(chroma(rgb, s), y.shape)
    if s["chroma_fine"]["amount"]:
        tint = fine_chroma(rgb, tint, y, s)
    sky, ratio = noise(y, good)
    s["noise_sky"] = sky if s["noise_sky"] is None else s["noise_sky"]
    s["noise_ratio"] = ratio if s["noise_ratio"] is None else s["noise_ratio"]
    y = strips(y, lambda t: denoise_piece(t, s))
    report("denoised", y)
    if detail is not None and s["sharp"]["amount"]:
        ok = np.isfinite(detail)
        y = y + sharpen(y, fill(detail, ok), s["sharp"]) * ok
        report("detail", y)
    flat = np.where(good, linear(y, tint) * 1e-5, 0).astype("f4")
    y = display(y, s, report)
    y = lift(y, field(y, s), tint, s).astype("f")
    if s["highlight"]["start"] is not None:
        y = highlight(y, s["highlight"])
    report("lift", y)
    low_, high = y[good].min(), y[good].max()
    if not 0 < low_ <= high < 1:
        raise ValueError(
            f"Luminance leaves (0, 1): {low_} {high}. Raise ghs.white or move the zeros"
        )
    out = combine(y, tint, s["ceiling"])
    error = float(abs(lum(out) - y).max())
    if error > 5e-7:
        raise ValueError(f"The colour step changed the luminance by {error}")
    return out * good, flat, s, error


# -------------------------------------------------------------------- output
def store(path, data, header, layer, good=None, notes=(), **cards):
    h = header.copy()
    h["LAYER"], h["ROWORDER"] = layer, "BOTTOM-UP"
    for key, value in cards.items():
        h[key] = value
    for line in notes:
        h.add_history(line)
    hdus = [fits.PrimaryHDU(data, h)]
    if good is not None:
        hdus.append(
            fits.ImageHDU(good.astype("u1"), WCS(header, naxis=2).to_header(), name="FOOTPRINT")
        )
    fits.HDUList(hdus).writeto(path, overwrite=True)
