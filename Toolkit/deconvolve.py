"""Mild deconvolution of a signed band, and an exact match to one Gaussian PSF.

A few damped Richardson-Lucy steps are mixed in only where structure beats the noise.
The PSF is a diffraction model of the telescope pupil, turned to the image and tuned on
isolated stars. Only its core enters the solution. Wings and spikes count as real light,
so they are neither removed nor boosted. Everything is linear and signed, NaN stays NaN.

A linear Tikhonov kernel leaves rings at equal star width, because nothing is measured
beyond the diffraction cutoff. `match` uses it only to broaden bands to a common PSF.
"""

import itertools

import cv2
import numpy as np
from astropy.io import fits
from scipy import fft
from scipy.ndimage import shift as move
from scipy.optimize import least_squares

HALF = 60  # PSF half size in pixels
# Gain is one half where the local fine structure variance is this many times the noise.
FLOOR = 3.0
PEDESTAL = 30  # noise sigmas added under the signal, fixed so crops match the full frame


def gauss(a, s):
    return cv2.GaussianBlur(a, (0, 0), s, borderType=cv2.BORDER_REFLECT_101)


def radius(half=HALF):
    y, x = np.mgrid[-half : half + 1, -half : half + 1]
    return np.hypot(x, y)


def taper(r, inner, outer):
    """One inside, zero outside, smooth between."""
    t = np.clip((outer - r) / (outer - inner), 0, 1)
    return t * t * (3 - 2 * t)


def square(angle, side, step):
    m = int(np.ceil(side / step))
    y, x = np.mgrid[-m : m + 1, -m : m + 1] * step
    a = np.deg2rad(angle)
    u, v = x * np.cos(a) + y * np.sin(a), y * np.cos(a) - x * np.sin(a)
    k = np.clip((side / 2 - abs(u)) / step + 0.5, 0, 1)
    k *= np.clip((side / 2 - abs(v)) / step + 0.5, 0, 1)
    return (k / k.sum()).astype("f4")


def diffraction(pupil, throughput, pixel, angle, squares, over=3):
    """Broadband PSF from the telescope pupil, with detector and drizzle pixels.

    pupil, throughput: FITS files of the STPSF data. angle: turn from the pupil to the image,
    degrees. squares: (angle, side in arcsec) of each pixel shape that blurs the image.
    """
    pupil, head = fits.getdata(pupil, header=True)
    t = fits.getdata(throughput, 1)
    wave, flux = t["WAVELENGTH"].astype(float) * 1e-10, t["THROUGHPUT"].astype(float)
    use = flux > 0.02 * flux.max()
    edge = np.linspace(wave[use].min(), wave[use].max(), 12)
    n = (2 * HALF + 1) * over
    out_axis = (np.arange(n) - (n - 1) / 2) * pixel / over / 206264.8
    in_axis = (np.arange(len(pupil)) - (len(pupil) - 1) / 2) * head["PUPLSCAL"]
    psf = np.zeros((n, n))
    for lo, hi in itertools.pairwise(edge):
        lam = (lo + hi) / 2
        e = np.exp(-2j * np.pi * np.outer(out_axis, in_axis) / lam).astype("c8")
        amp = e @ pupil.astype("f4") @ e.T
        psf += flux[(wave >= lo) & (wave < hi)].mean() * abs(amp) ** 2 / lam**2
    turn = cv2.getRotationMatrix2D(((n - 1) / 2,) * 2, angle, 1)
    psf = cv2.warpAffine(psf.astype("f4"), turn, (n, n), flags=cv2.INTER_CUBIC)
    for turned, side in squares:
        psf = cv2.filter2D(psf, -1, square(turned, side, pixel / over))
    psf = psf.reshape(2 * HALF + 1, over, -1, over).mean((1, 3))
    return psf / psf.sum()


def fit_star(a, xy, psf, fit=14, half=44):
    """Position, flux and sky of one star. Returns the centered unit-flux stamp too."""
    x, y = xy
    stamp = a[y - half : y + half + 1, x - half : x + half + 1]
    if stamp.shape != (2 * half + 1,) * 2 or not np.isfinite(stamp).all():
        return None
    pad = HALF - half - 3
    m = psf[pad:-pad, pad:-pad]
    zone = radius(half) < fit

    def solve(p):
        z = move(m, (p[1] - 5, p[0] - 5), order=3)[3:-3, 3:-3][zone]
        q = np.c_[z, np.ones(z.size)]
        c = np.linalg.lstsq(q, stamp[zone], rcond=None)[0]
        return c, (q @ c - stamp[zone]) / abs(c[0])

    o = least_squares(lambda p: solve(p)[1], [5.0, 5.0], diff_step=0.01)
    dx, dy = o.x - 5
    flux, sky = solve(o.x)[0]
    centered = move((stamp - sky) / flux, (-dy, -dx), order=5, mode="nearest")
    return {
        "x": x + dx,
        "y": y + dy,
        "flux": flux,
        "sky": sky,
        "rms": np.std(o.fun) / m.max(),
        "stamp": centered,
    }


def build_psf(a, base, train, residual=False):
    """Diffraction model `base`, then a small smooth core correction from training stars.

    residual: also add the point-symmetric rest of the star core, where it exceeds noise.
    """
    rows = [s for xy in train if (s := fit_star(a, xy, base))]
    stack = np.median([s["stamp"] for s in rows], 0)
    zone = radius(44) < 12
    cut = np.s_[HALF - 44 : HALF + 45, HALF - 44 : HALF + 45]

    def mix(p):
        z = cv2.GaussianBlur(base, (0, 0), max(abs(p[0]), 0.05))
        return z[cut][zone] * p[1] - stack[zone]

    p = least_squares(mix, [0.5, 1.0], diff_step=0.02).x
    psf = cv2.GaussianBlur(base, (0, 0), max(abs(p[0]), 0.05))
    if residual:  # The odd part is centering error.
        extra = stack / p[1] - psf[cut]
        extra = (extra + extra[::-1, ::-1]) / 2 * taper(radius(44), 6, 11)
        psf[cut] += extra
    psf = np.maximum(psf, 0) * taper(radius(), HALF - 8, HALF)
    return (psf / psf.sum()).astype("f4"), float(abs(p[0])), rows


def bell(fwhm, pixel):
    g = np.exp(-4 * np.log(2) * (radius() * pixel / fwhm) ** 2)
    return g / g.sum()


def kernel(psf, goal, ridge, half=HALF):
    """Tikhonov correction kernel: a + gain * (k conv a). Sums to zero."""
    n = 256
    roll = lambda z: np.roll(np.pad(z, (0, n - len(z))), (-HALF, -HALF), (0, 1))
    h, t = np.fft.rfft2(roll(psf)), np.fft.rfft2(roll(goal))
    c = np.conj(h) * (t - h) / (abs(h) ** 2 + ridge)
    k = np.roll(np.fft.irfft2(c, (n, n)), (half, half), (0, 1))[: 2 * half + 1, : 2 * half + 1]
    w = taper(radius(half), half - 10, half)
    k = k * w
    k -= w * (k.sum() / w.sum())
    return k.astype("f4")


def noise(a):
    """Robust fine-scale scatter of the faint tiles, and the median signal."""
    rows = []
    for j in range(40, a.shape[0] - 136, 256):
        for i in range(40, a.shape[1] - 136, 256):
            t = a[j : j + 128, i : i + 128]
            if np.isfinite(t).all():
                d = (gauss(t, 1.25) - gauss(t, 3.5))[12:-12, 12:-12]
                rows.append((np.median(t), 1.4826 * np.median(abs(d - np.median(d)))))
    rows = np.array(rows)
    faint = rows[:, 0] <= np.percentile(rows[:, 0], 30)
    return float(np.median(rows[faint, 1])), float(np.median(rows[:, 0]))


def solid(a):
    """Close NaN with nearby values for the convolution only, and flag the safe area."""
    ok = np.isfinite(a)
    if ok.all():
        return a, np.ones_like(a)
    z, mass = np.where(ok, a, 0).astype("f4"), ok.astype("f4")
    fill = gauss(z, 4) / np.maximum(gauss(mass, 4), 1e-3)
    safe = cv2.erode(ok.astype("uint8"), np.ones((9, 9), "uint8")).astype("f4")
    return np.where(ok, a, fill).astype("f4"), gauss(safe, 3) * ok


def confidence(z, s, floor=FLOOR, reach=6.0):
    """Zero in empty noise, one on real structure. Wide enough to keep source flux."""
    power = gauss((gauss(z, 1.25) - gauss(z, 3.5)) ** 2, reach)
    excess = np.maximum(power - s**2, 0)
    return excess / (excess + floor * s**2)


def core(psf, inner, outer):
    """PSF without its outer wings, so the wings and spikes are treated as real light."""
    k = psf * taper(radius(), inner, outer)
    return (k / k.sum()).astype("f4")


def scatter(a, s, level):
    """Noise map: sky noise s, photon noise doubles the variance at signal = level."""
    return s * np.sqrt(1 + np.maximum(gauss(a, 3.0), 0) / level)


def lucy(a, psf, steps, sigma, base, damp=2.0):
    """Damped Richardson-Lucy (White 1994) for signed data with Gaussian-like noise.

    The signal sits on the pedestal base, so negative pixels survive. sigma may be a map.
    Returns the change to add to the input, which keeps the deepest negatives too.
    """
    z, _ = solid(a)
    shape = [fft.next_fast_len(n + 2 * HALF, real=True) for n in z.shape]
    pad = [(HALF, n - m - HALF) for n, m in zip(shape, z.shape)]
    grow = lambda q: np.pad(q, pad, mode="reflect").astype("f4")
    clean = np.maximum(z + base, base * 0.1)
    d = grow(clean)
    level = grow(np.broadcast_to(np.float32(sigma), z.shape)) * damp
    k = np.zeros(shape, "f4")
    k[: len(psf), : len(psf)] = psf
    h = fft.rfft2(np.roll(k, (-HALF, -HALF), (0, 1)), workers=3)
    conv = lambda q, f: fft.irfft2(fft.rfft2(q, workers=3) * f, shape, workers=3)
    u = d.copy()
    for _ in range(steps):
        m = np.maximum(conv(u, h), base * 0.1)
        t = np.minimum(((d - m) / level) ** 2, 1)
        u *= np.maximum(1 + conv((d - m) / m * t * t * (3 - 2 * t), np.conj(h)), 0)
    return u[HALF : HALF + a.shape[0], HALF : HALF + a.shape[1]] - clean


def deconvolve(a, psf, s, steps, inner, outer, level, floor=FLOOR, damp=2.0):
    """Sharpen one signed linear band. Works on crops; a border of 60 px is enough.

    steps: iterations. inner, outer: pixel taper of the PSF core, past the first Airy ring.
    level: signal where photon noise equals sky noise.
    psf: unit-sum array from build_psf. s: sky noise from noise() on the whole band.
    """
    z, safe = solid(a)
    sigma = scatter(z, s, level)
    change = lucy(z, core(psf, inner, outer), steps, sigma, PEDESTAL * s, damp)
    change *= confidence(z, sigma, floor) * safe
    return np.where(np.isfinite(a), z + change, np.nan).astype("f4")


def match(a, psf, fwhm=0.60, ridge=1e-4, pixel=0.05):
    """Linear match of a band to one Gaussian PSF, Airy ring and wings included.

    Meant for the color components at 0.6 arcsec, on the bands before deconvolution.
    """
    ok = np.isfinite(a)
    k = kernel(psf, bell(fwhm, pixel), ridge)
    k[HALF, HALF] += 1
    f = lambda z: cv2.filter2D(z.astype("f4"), -1, k, borderType=cv2.BORDER_CONSTANT)
    mass = f(ok)
    out = f(np.where(ok, a, 0)) / np.maximum(mass, 0.3)
    return np.where(ok & (mass > 0.3), out, np.nan).astype("f4")
