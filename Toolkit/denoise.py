"""Weight-aware noise reduction of signed layers: starlet shrinkage and GraXpert.

Noise maps come from the weight of the mosaic, capped by the scatter actually present.
Pixels outside the footprint stay NaN, and the coarse light of `multiscale` is never
touched, so neither method shifts the background.
"""

import subprocess

import cv2
import numpy as np
from astropy.io import fits
from scipy.optimize import least_squares

KERNEL = np.array([1, 4, 6, 4, 1], "f4") / 16


SCALES = 5
# Significance in units of the local noise, from fine to coarse.
THRESHOLDS = (2.8, 2.6, 2.4, 2.2, 2.0)
MODEL = "3.0.2"
# How strong whitened pixel noise looks to GraXpert after its own scaling. On an F555W
# crop with known truth, 0.0015 to 0.006 cleaned correlated grain. At 0.025 and in raw
# noisy layers the network kept grain blobs as if they were stars.
GRAIN = 0.006


def gauss(a, s):
    return cv2.GaussianBlur(a, (0, 0), s, borderType=cv2.BORDER_REFLECT)


def smooth(a, step):
    k = np.zeros(4 * step + 1, "f4")
    k[::step] = KERNEL
    return cv2.sepFilter2D(a, -1, k, k, borderType=cv2.BORDER_REFLECT)


def starlet(a, scales=SCALES):
    planes = []
    for j in range(scales):
        nxt = smooth(a, 2**j)
        planes.append(a - nxt)
        a = nxt
    return planes, a


def fill(a):
    """Replace missing pixels by a normalized local mean so filters can run."""
    ok = np.isfinite(a)
    out = np.where(ok, a, 0).astype("f4")
    if ok.all():
        return out, ok
    num, den, guess = out.copy(), ok.astype("f4"), np.zeros_like(out)
    todo = ~ok
    for s in (2, 8, 32, 128):
        d = gauss(den, s)
        use = todo & (d > 0.02)
        guess[use] = (gauss(num, s) / np.maximum(d, 1e-6))[use]
        todo &= ~use
    out[~ok] = guess[~ok]
    return out, ok


def blocks(a, n=24):
    h, w = a.shape[0] // n, a.shape[1] // n
    return a[: h * n, : w * n].reshape(h, n, w, n).swapaxes(1, 2).reshape(h, w, -1)


def local_scatter(band, n=24):
    """Largest block MAD among neighbours, so a noisy side keeps its own level."""
    b = 1.4826 * np.median(np.abs(blocks(band, n)), axis=2).astype("f4")
    b = cv2.dilate(b, np.ones((3, 3), "u1"))
    return cv2.resize(b, band.shape[::-1], interpolation=cv2.INTER_LINEAR)


def normal(weight):
    """Pixels outside tapered edges. WHT units differ between bands."""
    return weight > min(32, 0.3 * float(np.median(weight)))


def noise_maps(a, weight):
    """Per-scale noise from WHT, capped by the scatter actually present.

    WHT includes an edge taper and overstates noise there. Structure can only raise
    the measured scatter, so the smaller of the two never treats an arm as noise.
    """
    planes, _ = starlet(a)
    base = 1 / np.sqrt(np.maximum(weight, 1e-3))
    faint = gauss(a, 12)
    good = blocks(normal(weight).astype("f4")).mean(2) > 0.99
    dark = blocks(faint).mean(2)
    use = good & (dark < np.percentile(dark[good], 25))
    maps, factors = [], []
    for j, p in enumerate(planes):
        ratio = 1.4826 * np.median(np.abs(blocks(p * np.sqrt(weight))), axis=2)
        c = float(np.median(ratio[use]))
        model = c * np.sqrt(gauss(np.minimum(base, 10) ** 2, max(1, 2**j)))
        maps.append(np.minimum(model, local_scatter(p, max(24, 8 * 2**j))))
        factors.append(c)
    return maps, factors


def multiscale(a, maps, floor=0.12, level=None):
    """Shrink insignificant starlet coefficients.

    level is the grain to leave in the finest plane. Places already below it are kept,
    so the strength follows the local noise. None applies the same floor everywhere.
    """
    planes, out = starlet(a)
    for j, (p, s) in enumerate(zip(planes, maps)):
        s = np.maximum(s, 1e-5)
        z = p / s
        power = np.sqrt(gauss(np.minimum(np.abs(z), 12) ** 2, max(0.9, 0.6 * 2**j)))
        t = THRESHOLDS[j]
        m = np.clip((power - 0.6 * t) / (0.5 * t), 0, 1)
        m = m * m * (3 - 2 * m)
        # Dark detail must flank a bright peak or belong to something extended.
        # Otherwise single noise troughs survive as black specks.
        peak = np.clip((z - 3.5) / 2, 0, 1)
        width = 4 * 2**j + 1
        near = cv2.dilate(peak, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width)))
        wide = np.sqrt(gauss(np.minimum(np.abs(z), 4) ** 2, 2.5 * 2**j))
        near = np.maximum(near, np.clip((wide - 1.35) / 0.5, 0, 1))
        m = np.where(
            z < 0, np.maximum(m, np.clip((-z - 3.5) / 2, 0, 1)) * near, np.maximum(m, peak)
        )
        rest = floor
        if level is not None:
            rest = np.maximum(floor, np.minimum(1, level / np.maximum(maps[0], 1e-5)))
        out = out + p * (m + (1 - m) * rest)
    return out


def blend(a, clean, maps, level):
    """Use the denoised value only where the local noise exceeds the target grain."""
    s = np.maximum(gauss(maps[0], 2), 1e-5)
    return a + (1 - np.minimum(1, level / s)) * (clean - a)


def to_unit(a):
    """Reversible linear map into 0..1. GraXpert clips anything outside."""
    lo = float(a.min())
    span = float(a.max()) - lo
    lo -= 0.001 * span
    span *= 1.002
    return ((a - lo) / span).astype("f4"), lo, span


def graxpert(a, work, name, run, strength=1.0):
    """Run the official command line on one full frame and undo the scaling.

    An existing output with this name is reused. Start a new work folder when the input
    or the test frame changes.
    """
    dst = work / (name + "_out.fits")
    unit, lo, span = to_unit(a)
    if not dst.exists():
        src = work / (name + ".fits")
        fits.writeto(src, unit, overwrite=True)
        cmd = [str(run), "-cli", "-cmd", "denoising", "-ai_version", MODEL]
        cmd += ["-strength", str(strength), "-gpu", "true", "-batch_size", "4"]
        cmd += ["-output", dst.stem, str(src)]
        with open(work / (name + ".log"), "w") as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=log, cwd=work)
        src.unlink()
    out = fits.getdata(dst).astype("f4")
    assert out.shape == a.shape
    return out * span + lo


def whiten(a, maps):
    """Remove broad light and divide by local noise so grain is uniform."""
    wide = gauss(a, 24)
    s = np.maximum(gauss(maps[0], 1.5), 1e-3)
    return (a - wide) / s, wide, s


def carrier(shape, grain_level):
    """Smooth wave that sets how strong the grain looks to the network.

    GraXpert scales each frame by 0.04 / MAD. Whitened pixel noise is about 1 / 0.31,
    and a large wave of known amplitude fixes the MAD. It is subtracted afterwards.
    """
    amplitude = 0.04 / 0.31 / grain_level * np.sqrt(2)
    y, x = np.mgrid[: shape[0], : shape[1]].astype("f4")
    return (amplitude * np.sin(2 * np.pi * (x + 0.37 * y) / 1200)).astype("f4")


def mesh(a, size=3):
    """Two-pixel checkerboard and stripes, by demodulating the Nyquist frequencies."""
    y, x = np.indices(a.shape) % 2
    found = np.zeros_like(a)
    for odd in ((x + y) % 2, x, y):
        sign = (1 - 2 * odd).astype("f4")
        found += gauss(a * sign, size) * sign
    return found


def graxpert_even(a, maps, work, name, run, grain_level=GRAIN):
    z, wide, s = whiten(a, maps)
    wave = carrier(a.shape, grain_level)
    out = graxpert(z + wave, work, name, run) - wave
    # The network adds a faint two-pixel mesh in noisy areas. These layers are blurred
    # to 0.2 arcsec and hold no signal there, so remove only that pattern.
    return wide + s * (out - mesh(np.clip(out, -20, 20)))


def psf(dy, dx, fwhm=4.2):
    return np.exp(-(dy**2 + dx**2) * 4 * np.log(2) / fwhm**2)


def fit(cut):
    """Round Gaussian plus constant. Returns FWHM, peak and offset or None."""
    r = cut.shape[0] // 2
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    edge = np.hypot(yy, xx) >= r - 1
    b = float(np.median(cut[edge]))

    def model(p):
        return p[0] * psf(yy - p[1], xx - p[2], p[3]) + p[4]

    scale = max(float(cut[r, r] - b), 1e-6)
    try:
        s = least_squares(
            lambda p: ((model(p) - cut) / scale).ravel(),
            [scale, 0, 0, 4.2, b],
            bounds=([0, -2, -2, 1.5, -np.inf], [np.inf, 2, 2, 12, np.inf]),
            max_nfev=60,
        )
    except ValueError:
        return None
    ok = s.success and s.x[0] > 0 and s.x[3] < 11.5
    return (float(s.x[3]), float(s.x[0]), float(s.x[4])) if ok else None


def read_mosaic(path):
    """Signed mosaic with its gaps, its weight and its header."""
    with fits.open(path) as h:
        a, w = h["SCI"].data.astype("f4"), h["WHT"].data.astype("f4")
        head = h["SCI"].header.copy()
    return a, np.where(np.isfinite(a), np.nan_to_num(w), 0), head


def load(path):
    """Mosaic with its gaps filled, its weight, the footprint and the header."""
    a, w, head = read_mosaic(path)
    a, ok = fill(a)
    return a, w, ok, head


def starlet_layer(path):
    """One mosaic after the starlet denoise. Gaps stay NaN."""
    a, w, ok, _ = load(path)
    return np.where(ok, multiscale(a, noise_maps(a, w)[0]), np.nan)


def network_layer(path, work, dest, run):
    """GraXpert on noise-normalized pixels, used only where noise exceeds the usual grain.

    REMOVED keeps the difference. `work` caches the network output by file name.
    """
    work.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    a, w, ok, head = load(path)
    maps, _ = noise_maps(a, w)
    level = float(np.median(maps[0][normal(w)]))
    clean = graxpert_even(a, maps, work, path.stem, run)
    out = np.where(ok, blend(a, clean, maps, level), np.nan).astype("f4")
    for key in ("CHECKSUM", "DATASUM"):
        head.remove(key, ignore_missing=True)
    head["METHOD"] = "graxpert_blend"
    head["GRAINLEV"] = (level, "Finest-plane grain kept")
    head["HISTORY"] = f"GraXpert {MODEL} after noise normalization, blended by noise."
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.ImageHDU(out, head, name="SCI"),
            fits.ImageHDU(np.where(ok, a - out, np.nan).astype("f4"), name="REMOVED"),
            fits.ImageHDU(w, name="WHT"),
        ]
    ).writeto(dest / path.name, checksum=True, overwrite=True)
    return level


def removed_grain(raw, clean, use, limit=5):
    """Noise that a denoiser took away. Outliers above `limit` local sigma are set to 0."""
    g = np.where(use, raw - clean, 0)
    power = np.minimum(g**2, np.percentile(g**2, 97))
    s = np.sqrt(cv2.GaussianBlur(power, (0, 0), 20))
    return np.where(np.abs(g) > limit * np.maximum(s, 1e-6), 0, g)
