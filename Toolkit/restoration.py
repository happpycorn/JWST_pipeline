"""Regularized, per-band display restoration adapted from N159 trials 53A and 53B."""

import cv2 as cv
import numpy as np
from astropy.io import fits
from scipy import fft


def read_psf(path, band, header, grid):
    """Select a centered PSF in image pixels, including the archived BANDn format."""
    data, meta = fits.getdata(path, header=True)
    if data.ndim == 3:
        matches = [i for i in range(len(data)) if band and meta.get(f"BAND{i+1}") == band]
        if len(matches) != 1:
            raise ValueError("Supply --band matching a unique BANDn entry in the PSF cube")
        data = data[matches[0]]
    elif band:
        raise ValueError("--band is only used for a PSF cube")
    label = band or meta.get("FILTER")
    if label and header.get("FILTER") and label not in (header["FILTER"], header.get("PUPIL")):
        raise ValueError("The PSF band differs from the image filter and pupil")
    scale = meta.get("PSFPIXSC", meta.get("PIXSCALE"))
    if scale is not None and grid.has_celestial:
        scales = np.array([s.to_value("arcsec") for s in grid.proj_plane_pixel_scales()])
        if not np.allclose(scales, float(scale), rtol=0.01):
            raise ValueError("PSF and image pixel scales differ by more than 1%")
    return data


def design(psf, mode):
    """Return a 53×53 zero-sum correction, applied in addition to the original."""
    k = np.asarray(psf, dtype=np.float64)
    if (k.ndim != 2 or k.shape[0] != k.shape[1] or k.shape[0] % 2 != 1
            or not 17 <= len(k) <= 511 or not np.isfinite(k).all() or k.sum() <= 0):
        raise ValueError("Expected a finite odd square PSF of size 17–511 with positive sum")
    if mode not in ("A", "B"):
        raise ValueError("Choose mode A or B")
    if not np.isclose(k.sum(), 1, atol=1e-7, rtol=0):
        k = k / k.sum()
    radius = len(k) // 2
    if k[radius, radius] != k.max() or not np.allclose(k, k[::-1, ::-1], atol=k.max()*1e-5):
        raise ValueError("The real transfer model needs a centered, centrosymmetric PSF")

    def transfer(stamp):
        r = len(stamp) // 2
        padded = np.zeros((512, 512))
        padded[256-r:257+r, 256-r:257+r] = stamp
        return fft.fft2(fft.ifftshift(padded)).real

    f = fft.fftfreq(512)
    q = np.hypot(f[:, None], f[None, :])
    h = transfer(k)
    if mode == "A":
        # Adapt the gain cutoff to the half-maximum width of the central lobe.
        profile = k[radius, radius:radius+9] / k[radius, radius]
        if profile[-1] >= 0.5:
            raise ValueError("PSF too wide for the 53A half-maximum estimator")
        width = 2 * np.interp(0.5, profile[::-1], np.arange(9)[::-1])
        cutoff = 0.161 * np.clip((5.15 / width)**1.25, 0.95, 2.65)
        penalty = 0.023 + 0.13 * (q / cutoff)**4
        delta = 0.68 * h * (1 - h) / (h*h + penalty)
    else:
        # 53B's common response is defined in pixels of the chosen output grid.
        goal = (0.86 * np.exp(-2*np.pi**2 * 1.58**2 * q*q)
                + 0.14 * np.exp(-2*np.pi**2 * 3.9**2 * q*q)) * np.exp(-(q/0.182)**6)
        penalty = 0.00035 + 0.0025 * (q / 0.13)**8
        gain = goal*h / (h*h + penalty)
        gain += penalty / (h*h + penalty) * np.minimum(1, goal / np.maximum(h, 1e-5))
        delta = gain * np.exp(-(q / 0.213)**12) - 1

    y, x = np.mgrid[-26:27, -26:27]
    taper = np.clip((26 - np.hypot(x, y)) / 6, 0, 1)
    window = taper*taper * (3 - 2*taper)
    kernel = fft.fftshift(fft.ifft2(delta).real)[230:283, 230:283] * window
    kernel[26, 26] -= kernel.sum()
    if not np.isfinite(kernel).all() or np.max(1 + transfer(kernel)) >= 3:
        raise ValueError("Correction exceeds the 53-series gain limit")
    return kernel.astype(np.float32)


def _blur(x, sigma):
    return cv.GaussianBlur(x, (0, 0), sigma, borderType=cv.BORDER_REFLECT_101)


def statistics(image):
    """Estimate a noise proxy in faint, fully covered 128-pixel tiles."""
    samples = []
    for y in range(48, image.shape[0] - 140, 416):
        for x in range(48, image.shape[1] - 140, 416):
            tile = image[y:y+128, x:x+128].astype(np.float32)
            if not np.isfinite(tile).all():
                continue
            detail = (_blur(tile, 1.25) - _blur(tile, 3.5))[12:-12, 12:-12]
            samples.append((np.median(tile), 1.4826 * np.median(abs(detail - np.median(detail)))))
    if len(samples) < 10:
        raise ValueError("Too few usable tiles. Supply --noise and --mid from the larger field")
    levels, scatter = np.asarray(samples).T
    low, high, mid = np.percentile(levels, [10, 30, 50])
    return float(np.median(scatter[(levels >= low) & (levels <= high)])), float(mid)


def restore_block(image, kernel, noise, mid):
    """Limit local gain and keep the correction away from coverage gaps."""
    good = np.isfinite(image)
    clean = np.where(good, image, 0)
    safe = 1.0
    if not good.all():
        safe = cv.erode(good.astype("uint8"), np.ones(kernel.shape, "uint8")).astype("f")
        safe *= _blur(safe, 4)
    background = _blur(clean, 3.5)
    power = _blur((_blur(clean, 1.25) - background)**2, 3)
    confidence = power / (power + 3*noise**2 + (0.0015*background)**2)
    cap = 0.22 * abs(clean) + 0.01 * mid
    delta = cv.filter2D(clean, -1, kernel, borderType=cv.BORDER_REFLECT_101)
    return image + cap * np.tanh(confidence * safe * delta / cap)


def restore(image, args, header, grid):
    """Process the temporary output in stripes, keeping an untouched upper halo."""
    kernel = design(read_psf(args.psf, args.band, header, grid), args.mode)
    # The reference implementation samples tiles in top-down display order.
    if header.get("ROWORDER") == "BOTTOM-UP":
        image = image[::-1]
    noise, mid = args.noise, args.mid
    if noise is None and mid is None:
        noise, mid = statistics(image)
    if not all(v is not None and np.isfinite(v) and v > 0 for v in (noise, mid)):
        raise ValueError("Both noise and mid must be positive, finite scales")

    halo = 80
    previous = None
    for start in range(0, len(image), 640):
        stop = min(start + 640, len(image))
        top = max(0, start - halo)
        block = image[top:stop+halo].astype(np.float32, order="C")
        if previous is not None:
            block[:halo] = previous
        previous = block[stop-top-halo:stop-top].copy()
        trial = restore_block(block, kernel, noise, mid)
        if not np.array_equal(np.isfinite(block), np.isfinite(trial)):
            raise ValueError("Restoration changed valid support")
        image[start:stop] = trial[start-top:stop-top]
    return {"R53MODE": args.mode, "R53NOISE": noise, "R53MID": mid,
            "R53BAND": args.band or header.get("FILTER", "unknown")}
