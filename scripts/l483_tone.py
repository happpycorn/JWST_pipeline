"""L483 starless colour and tone, ported from the N159 51B/53D recipe.

    fixed-basis fit -> luminance mix -> adaptive denoise -> GHS -> large-scale HDR
    -> circular LHE -> dark clouds -> wavelets and curves -> v44 lift
    -> RGB/Y chroma applied to that fixed luminance (53D)

Every step and formula is N159's. Only zero points, scales and a few levels in
SETTINGS differ; each changed value carries the N159 number in a comment.
Units are MJy/sr (N159 worked in Siril x 1e6 = 15.259 x MJy/sr).

Input folder: <band>.fits for the six bands, HDU 1 DISPLAY (MJy/sr, bottom-up,
starless, signed, NaN outside the observation) and HDU 2 FOOTPRINT.

    jwst_env/bin/python scripts/l483_tone.py INPUT OUTPUT [--settings my.json]
                        [--components OUTPUT/components.fits]
"""
import argparse
import ctypes as ct
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2 as cv
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage

from scripts.run_l483_rgb_narrow import BANDS, LABELS, build_basis

SETTINGS = {
    "threads": 5,
    # --- component fit (51B n159_color.project) ---
    "rel_floor": 0.08,
    "sample_step": 4,              # stride of the pixels that set band scales and sigmas
    "required": ["F115W", "F335M", "F444W", "F470N"],  # outer edge of the picture
    # --- luminance mix: x = (value - zero) / scale + offset ---
    # Zeros put the L483 sky medians (F470N .63, F335M .293, F444W .477, F115W .553)
    # at .05 .07 .05 .15. They move with the sky level of the input.
    "warm": {"zero": 0.474, "scale": 3.54, "offset": 0.003},    # N159 zero 4, scale 54 = .262, 3.54
    "mid": {"zero": 0.200, "scale": 1.05, "offset": -0.019},    # N159 2.1, 16 = .138, 1.05
    "red": {"zero": 0.330, "scale": 6.50, "offset": 0.027},     # N159 6.5, 39 = .426, 2.56
    "blue": {"zero": 0.490, "scale": 0.40, "offset": -0.008},   # N159 4.6, 12 = .301, .786
    "mix_red": [1.09],                    # warm
    "mix_green": [0.47, 0.095, 0.435],    # mid, warm, red
    "mix_blue": [0.73, 0.37],             # mid, blue
    # --- adaptive denoise (light.denoise_piece) ---
    "noise_sky": None,             # None: measured on this image (N159 .00535)
    "noise_ratio": None,           # None: measured (N159 .876)
    "noise_relative": 0.005,
    "denoise": [0.45, 0.35, 0.20, 0.10],   # N159 .97 .97 .84 .54
    "denoise_scale": [None, 1.0, 0.60, 0.36],
    # --- F200W detail for the long-wave luminance (not in N159) ---
    "sharp": {"band": "F200W", "amount": 1.6, "match": 1.4, "window": 10, "noise": 1.7, "power": 3.5, "limit": 0.12},
    # --- GHS (process.ghs) ---
    "ghs": {"b": -0.835, "slope": 6.0, "sym": 0.157, "black": -0.030, "white": 180.0},  # N159 slope 3.25, white 84
    "shoulder": 0.92,              # start of a highlight rolloff for a low ghs.white; trial 08 used .90
    "black_protect": 0.006,
    # --- display chain (light.display) ---
    "hdr": {"levels": 7, "amount": 0.10, "knee": 0.355, "soft": 0.06},
    "lhe": {"radius": 300, "clip": 1.8, "amount": 0.12},
    "dark": {"amount": 0.060, "scale": 0.19, "floor": 0.10, "smooth": 2.70, "small": 2, "large": 8},
    "wave": {"amount": 1.0, "gain": [0.33, 0.55, 0.60, 0.45],
             "noise": [0.004, 0.004, 0.003, 0.003], "limit": 0.08},
    "curve": [0.008, 0.948, 0.064],
    "lift": {"amount": 0.045, "centre": 0.139, "width": 0.54, "sigma": [84, 252]},  # N159 amount .064
    # Lowers the glow around the protostar and keeps its bright point; "start" None switches it off.
    "highlight": {"start": 0.56, "top": 0.95, "to": 0.90, "slope": 1.8},
    "ceiling": 0.97,               # highest channel value that colour may reach
    # --- chroma (15/32/33) ---
    "chroma_sigma": 54,
    # N159 has only the wide blur. In cloud brighter than "sky" the colour follows the filaments.
    "chroma_fine": {"amount": 0.75, "sigma": 1.6, "sky": 0.10, "cloud": 0.35, "core": [5, 20]},
    "chroma_gain": 1.20,          # N159 1.03
    "chroma_stretch": [0.042, 0.925, 0.253, 2.45, 0.079],
    "linear_scale": 1e-5,
    "preview_width": 2400,
}
LUMA = np.array([0.39, 0.43, 0.18], "f")
_LIB = None


def merge(base, extra):
    """Overlay a JSON override on the defaults; unknown names are an error."""
    out = json.loads(json.dumps(base))
    for key, value in extra.items():
        if key not in out:
            raise KeyError(f"unknown setting: {key}")
        out[key] = merge(out[key], value) if isinstance(out[key], dict) else value
    return out


def library():
    global _LIB
    if _LIB is None:
        source = Path(__file__).with_name("l483_tone.cpp")
        with tempfile.TemporaryDirectory() as folder:
            so = Path(folder) / "l483_tone.so"
            subprocess.run(["g++", "-O3", "-march=native", "-fopenmp", "-fPIC", "-shared", "-std=c++17",
                            str(source), "-o", str(so)], check=True)
            _LIB = ct.CDLL(str(so))
        _LIB.disc.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 3 + [ct.c_float] * 2 + [ct.c_int]
        _LIB.spline.argtypes = [ct.c_void_p] * 2 + [ct.c_int] * 4
        _LIB.disc.restype = _LIB.spline.restype = None
    return _LIB


def lum(x):
    return LUMA[0] * x[0] + LUMA[1] * x[1] + LUMA[2] * x[2]


# ---------------------------------------------------------------- components
def load(folder):
    planes, header = [], None
    for band in BANDS:
        with fits.open(Path(folder) / f"{band}.fits") as f:
            data = f["DISPLAY"].data.astype("f4")
            if "FOOTPRINT" in f:
                data[f["FOOTPRINT"].data == 0] = np.nan
            header = header or WCS(f["DISPLAY"].header, naxis=2).to_header()
        if planes and data.shape != planes[0].shape:
            raise ValueError(f"{band} is on another grid: {data.shape} != {planes[0].shape}")
        planes.append(data)
    return planes, header


def outline(planes, required):
    """Pixels with every required band, and the same area with enclosed gaps included.

    A gap (saturated core, dead pixels) has no usable colour. Its components stay
    NaN and the mix is interpolated from the rim, so it cannot turn into a black dot.
    """
    seen = np.logical_and.reduce([np.isfinite(planes[BANDS.index(b)]) for b in required])
    return seen, ndimage.binary_fill_holes(seen)


def model(planes, s):
    step = s["sample_step"]
    w, sigma, _, _ = build_basis(np.stack([p[::step, ::step].ravel() for p in planes]).astype("f8"))
    # Column maximum 1, as in N159: each coefficient is in the units of its anchor band.
    return (w / w.max(0)).astype("f"), sigma.astype("f"), float(s["rel_floor"])


def project(v, fit):
    """51B n159_color.project for five columns. Signed samples and NaN are both accepted."""
    w, sigma, floor = fit
    m = np.isfinite(v)
    z = np.where(m, v, 0)
    weights = m / (sigma[:, None] ** 2 + (floor * z) ** 2)
    cross, rhs = [], []
    for j in range(5):
        idx = np.flatnonzero(w[:, j])
        wm = weights[idx] * w[idx, j, None]
        norm = np.maximum((wm * w[idx, j, None]).sum(0), 1e-16)
        rhs.append((wm * z[idx]).sum(0) / norm)
        cross.append([(k, (wm * w[idx, k, None]).sum(0) / norm)
                      for k in range(5) if k != j and w[idx, k].any()])
    h = np.zeros((5, v.shape[1]), "f")
    h[:3] = np.maximum(z[[0, 3, 4]], 0)
    original, cols = h, np.arange(h.shape[1])
    for it in range(160):
        check = (it + 1) % 12 == 0 or it == 159
        if check:
            prev = h.copy()
        for j in (3, 4, 0, 2, 1):      # features, then blue, red, mid
            q = rhs[j].copy()
            for k, c in cross[j]:
                q -= c * h[k]
            np.maximum(q, 0, out=h[j])
        if check:
            original[:, cols] = h
            keep = np.any(abs(prev - h) > 1e-5 * (1 + h), axis=0)
            if not keep.any():
                break
            cols, h = cols[keep], h[:, keep]
            rhs = [q[keep] for q in rhs]
            cross = [[(k, c[keep]) for k, c in row] for row in cross]
    return original


def decompose(planes, fit, inside, threads):
    H, W = inside.shape
    out = np.full((5, H, W), np.nan, "f")

    def block(y):
        m = inside[y:y + 8]
        if m.any():
            out[:, y:y + 8][:, m] = project(np.stack([p[y:y + 8][m] for p in planes]), fit)

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(block, range(0, H, 8)))
    return out


# ----------------------------------------------------------------- luminance
def channels(h, fit, s):
    """N159 display.intensity before the RGB weights: warm, green and blue mixes.

    warm = continuum at the feature band + feature excess. N159 used F335M there,
    L483 uses F470N, so the two continuum weights are the F470N row of the basis.
    The F187N excess (component 3) is fitted but never used.
    """
    b, m, r, _, p = h
    scaled = lambda x, k: (x - s[k]["zero"]) / s[k]["scale"] + s[k]["offset"]
    row = fit[0][BANDS.index("F470N")]
    u = scaled(row[1] * m + row[2] * r + p, "warm")
    mid = scaled(m, "mid")
    a, c, d = s["mix_green"]
    green = a * mid + c * u + d * scaled(r, "red")
    blue = s["mix_blue"][0] * mid + s["mix_blue"][1] * scaled(b, "blue")
    return np.stack([s["mix_red"][0] * u, green, blue]).astype("f")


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
    library().spline(a.ctypes.data, out.ctypes.data, *a.shape, r, threads)
    return out


def mult(v, levels):
    for i in range(levels):
        v = low(v, 1 << i)
    return v


def disc(x, s):
    r = s["lhe"]["radius"]
    a = np.ascontiguousarray(x, "f")
    p = cv.copyMakeBorder(np.uint16(np.clip(a, 0, 1) * 1023 + 0.5), r, r, r, r, cv.BORDER_REFLECT_101)
    out = np.empty_like(a)
    library().disc(p.ctypes.data, a.ctypes.data, out.ctypes.data, *a.shape, r,
                   s["lhe"]["clip"], s["lhe"]["amount"], s["threads"])
    return out


def strips(x, op, extra=192):
    a = np.empty_like(x)
    for k in range(0, len(x), 768):
        e, t = min(k + 768, len(x)), max(k - extra, 0)
        a[k:e] = op(x[t:min(e + extra, len(x))])[k - t:e - t]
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
    for d, share in ((ref - mid, 1.0), (mid - low_ref, ratio)):   # each on its own noise
        power = g(d * d, k["power"])
        noise = (k["noise"] * share * fine) ** 2
        out += d * np.clip(1 - noise / np.maximum(power, 1e-20), 0, 1)
    # The slope is set by the bright side of an edge, so it shrinks with y on the dark side.
    near = np.maximum(g(y, 3), 1e-3)
    out *= k["amount"] * np.sqrt(agree) * slope * np.clip(near / np.maximum(g(near, w), 1e-3), 0, 1) ** 2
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
    v = cv.GaussianBlur(np.maximum(mult(x, k["large"]) - mult(x, k["small"]), 0), (0, 0), k["smooth"])
    x -= k["amount"] * np.tanh(v / k["scale"]) * x * x / (x * x + k["floor"] ** 2)
    report("dark clouds", x)
    x = strips(x, lambda t: waves(t, s))
    report("wavelets", x)
    return x


def field(y, s):
    H, W = y.shape
    x = cv.resize(y, (W // 4, H // 4), interpolation=cv.INTER_AREA)
    a, b = s["lift"]["sigma"]
    return cv.resize(0.7 * blur(x, a / 4) + 0.3 * blur(x, b / 4), (W, H), interpolation=cv.INTER_CUBIC)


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
    small = np.stack([cv.resize(x, (-(-W // 8), -(-H // 8)), interpolation=cv.INTER_AREA) for x in rgb])
    z = a + c * np.tanh(d * np.arcsinh(e * 0.5 * (small + np.hypot(small, f))))
    ratio = z / np.maximum(lum(z), 1e-6) - 1
    ratio = np.stack([cv.GaussianBlur(x, (0, 0), s["chroma_sigma"] / 8) for x in ratio]) * s["chroma_gain"]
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
        hdus.append(fits.ImageHDU(good.astype("u1"), WCS(header, naxis=2).to_header(), name="FOOTPRINT"))
    fits.HDUList(hdus).writeto(path, overwrite=True)


def run(source, dest, settings, components=None):
    s = merge(SETTINGS, settings)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    cv.setNumThreads(s["threads"])
    start = time.time()
    report_log = {}

    def report(label, z):
        v = z[::8, ::8][good[::8, ::8]]
        report_log[label] = [round(float(q), 5) for q in np.nanpercentile(v, [0, 1, 10, 50, 90, 99, 100])]
        print(f"{time.time() - start:6.1f}s {label:12s}", report_log[label], flush=True)

    if components:
        with fits.open(components) as f:
            h, good, header = f[0].data.astype("f4"), f["FOOTPRINT"].data > 0, WCS(f[0].header, naxis=2).to_header()
            fit = (f["BASIS"].data.astype("f"), f["SIGMA"].data.astype("f"), s["rel_floor"])
    else:
        planes, header = load(source)
        seen, good = outline(planes, s["required"])
        fit = model(planes, s)
        h = decompose(planes, fit, seen, s["threads"])
        del planes
        store(dest / "components.fits", h, header, "L483_components", good,
              ["1 F115W 2 F335M 3 F444W continuum, 4 F187N excess (not coloured), 5 F470N excess"],
              BUNIT="MJy/sr")
        with fits.open(dest / "components.fits", mode="append") as f:
            f.append(fits.ImageHDU(fit[0], name="BASIS"))
            f.append(fits.ImageHDU(fit[1], name="SIGMA"))
    for label, x in zip(LABELS, h):
        report(label, x)

    rgb = channels(h, fit, s)
    del h
    seen = np.isfinite(rgb).all(0) & good
    report_log["interpolated_pixels"] = int((good & ~seen).sum())
    for x in rgb:
        x[:] = fill(x, seen)
    y = lum(rgb).astype("f")
    report("Y", y)
    store(dest / "Y_preDN.fits", np.where(good, y, np.nan).astype("f4"), header, "L483_Y_preDN", good,
          ["Linear luminance before denoise. Signed. Not photometric."])
    tint = enlarge(chroma(rgb, s), y.shape)
    if s["chroma_fine"]["amount"]:
        tint = fine_chroma(rgb, tint, y, s)
    del rgb

    sky, ratio = noise(y, good)
    s["noise_sky"] = sky if s["noise_sky"] is None else s["noise_sky"]
    s["noise_ratio"] = ratio if s["noise_ratio"] is None else s["noise_ratio"]
    y = strips(y, lambda t: denoise_piece(t, s))
    report("denoised", y)
    k = s["sharp"]
    if k["amount"]:
        with fits.open(Path(source) / f"{k['band']}.fits") as f:
            ref = f["DISPLAY"].data.astype("f4")
        ok = np.isfinite(ref)
        ref = fill(ref, ok)
        y = y + sharpen(y, ref, k) * ok
        report("F200W detail", y)
    out = np.where(good, linear(y, tint) * s["linear_scale"], 0).astype("f4")
    store(dest / "linear_RGB.fits", out, header, "L483_linear_RGB", good,
          ["Starless, denoised, before any stretch. Broad RGB ratios on the linear luminance."],
          STRETCH="NONE")
    del out

    y = display(y, s, report)
    y = lift(y, field(y, s), tint, s).astype("f")
    if s["highlight"]["start"] is not None:
        y = highlight(y, s["highlight"])
    report("lift", y)
    if not 0 < y[good].min() <= y[good].max() < 1:
        raise ValueError(f"display luminance leaves (0, 1): {y[good].min()} {y[good].max()}; "
                         "raise ghs.white or move the zeros")
    rgb = combine(y, tint, s["ceiling"])
    error = float(abs(lum(rgb) - y).max())
    if error > 5e-7:
        raise ValueError(f"luminance changed by {error}")
    rgb *= good
    store(dest / "SL_stretched.fits", rgb, header, "L483_SL_stretched", good,
          ["GHS/HDR/LHE/dark/wave/lift, then fixed-Y chroma. Display layer, not photometric."],
          STRETCH="APPLIED")
    H, W = y.shape
    width = min(W, s["preview_width"])
    view = cv.resize(rgb.transpose(1, 2, 0), (width, round(H * width / W)), interpolation=cv.INTER_AREA)
    # FITS rows run upwards; flip them so north is up and east is left.
    cv.imwrite(str(dest / "preview.png"), np.uint8(np.clip(view[::-1, :, ::-1], 0, 1) * 255 + 0.5))
    (dest / "settings.json").write_text(json.dumps(
        {"input": str(source), "settings": s, "basis": np.round(fit[0], 6).tolist(),
         "sigma": np.round(fit[1], 6).tolist(), "luminance_error": error,
         "levels_min_1_10_50_90_99_max": report_log, "seconds": round(time.time() - start, 1)}, indent=1))
    print(f"{time.time() - start:6.1f}s done, luminance error {error:.1e}")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("input")
    a.add_argument("output")
    a.add_argument("--settings", help="JSON file that overrides SETTINGS")
    a.add_argument("--components", help="reuse a saved components.fits and only redo the tone")
    o = a.parse_args()
    run(o.input, o.output, json.loads(Path(o.settings).read_text()) if o.settings else {}, o.components)
