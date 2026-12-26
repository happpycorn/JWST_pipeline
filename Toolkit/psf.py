"""PSF models for star subtraction and restoration, from STPSF stamps and exit pupils.

`stpsf_models.py` writes the stamps in its own environment. This module extends them to
60 arcsec and matches their core width to real stars. One star in five is held out and only
checks the fitted width.
"""

from pathlib import Path

import cv2 as cv
import numpy as np
from astropy.io import fits
from scipy.fft import ifft2
from scipy.ndimage import distance_transform_edt, map_coordinates

import config

from . import layers

SIZE = 4033  # Pixels across the far model.


def warp(src, ratio, n):
    offset = src.shape[0] // 2 - (n - 1) * 0.5 * ratio
    m = np.float64([[ratio, 0, offset], [0, ratio, offset]])
    return cv.warpAffine(src, m, (n, n), flags=cv.INTER_CUBIC | cv.WARP_INVERSE_MAP)


def far_wings(folder, b, step):
    """Propagate the STPSF exit pupil of one band to 60 arcsec, sampled at `step` arcsec."""
    ref, h = fits.getdata(folder / f"{b}_psf.fits", header=True)
    short = int(b[1:4]) < 240
    n, nfft = (4096, 8192) if short else (2048, 6144)
    path = Path(config.STPSF_DATA) / f"jwst_pupil_RevW_npix{n}.fits.gz"
    pup, hp = fits.getdata(path, header=True)
    pupil, size = pup[::-1].astype("f"), hp["PUPLDIAM"]
    waves = np.array([h[f"WAVE{i}"] for i in range(7)])
    weights = np.array([h[f"WGHT{i}"] for i in range(7)])
    weights /= weights.sum()
    assert 206264.806 * waves.min() * n / (2 * size) > 62
    p = np.load(folder / f"{b}.npz")
    a, opd = p["amp"], p["opd"]
    # Extend the phase over aperture edges that only the finer pupil resolves.
    mask = (cv.resize(a, (n, n)) < 0.001) & (pupil > 0.001)
    jj, ii = np.where(mask)
    near = distance_transform_edt(a < 0.5, return_distances=False, return_indices=True)
    edge = opd[tuple(near[:, jj * 1024 // n, ii * 1024 // n])]
    energy, pix = float((pupil**2).sum(dtype="d")), h["PIXELSCL"] * 2
    out = np.zeros((SIZE, SIZE), "f")
    for wave, weight in zip(waves, weights):
        phase = opd * np.float32(2 * np.pi / wave)
        phi = cv.phase(cv.resize(np.cos(phase) * a, (n, n)), cv.resize(np.sin(phase) * a, (n, n)))
        phi[jj, ii] = edge * (2 * np.pi / wave)
        wf = np.zeros((nfft, nfft), "complex64")
        wf[:n, :n].real, wf[:n, :n].imag = pupil * np.cos(phi), pupil * np.sin(phi)
        z = ifft2(wf, overwrite_x=True, workers=4)
        del wf
        light = np.fft.fftshift(z.real**2 + z.imag**2)
        del z
        pitch = 206264.806 * wave * n / (size * nfft)
        light *= np.float32(nfft**2 / energy * (pix / pitch) ** 2)
        out += np.float32(weight) * warp(light, step / pitch, SIZE)
    # Seven discrete wavelengths leave beads along the far spikes. Average the image over
    # the radial shift between neighbouring wavelengths, as a continuous spectrum would.
    gap = (waves.max() - waves.min()) / 6 / waves.mean()
    mid, whole = (SIZE - 1) / 2, np.zeros_like(out)
    scales = 1 + gap * (np.arange(24) + 0.5 - 12) / 24
    for k in scales:
        m = np.float64([[k, 0, mid - k * mid], [0, k, mid - k * mid]])
        whole += cv.warpAffine(
            out, m, (SIZE, SIZE), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
        ) / len(scales)
    out = whole
    wide = cv.GaussianBlur(np.maximum(out, 0), (0, 0), 0.48 * pix / step)
    old = cv.GaussianBlur(ref.astype("f"), (0, 0), 0.96) * 4
    test = warp(wide, h["PIXELSCL"] / step, len(old))
    y, x = np.indices(old.shape) - (len(old) - 1) * 0.5
    r = np.hypot(x, y) * h["PIXELSCL"]
    use = (r > 2.0) & (r < 5.6)
    gain = np.sum(test[use] * old[use]) / np.sum(test[use] ** 2)
    corr = np.corrcoef(old[use], test[use])[0, 1]
    print(b, "overlap correlation", round(corr, 4), "gain", round(float(gain), 4), flush=True)
    if corr < 0.85 or not 0.65 < gain < 1.45:
        raise ValueError(f"{b}: the wide model does not match the stamp")
    head = fits.Header({"FILTER": b, "PIXELSCL": step, "REFCORR": corr, "GAINREF": float(gain)})
    fits.writeto(folder / f"{b}_wide.fits", wide * gain, head, overwrite=True)


def radial(folder, band, pix):
    ps, h = fits.getdata(folder / f"{band}_psf.fits", header=True)
    px = h["pixELSCL"]
    # Detector pixel plus the interpolation onto the grid.
    ps = cv.GaussianBlur(ps.astype("f"), (0, 0), 2 * np.sqrt(0.48**2 + 1 / 12))
    bins = np.arange(0, 54.01, 0.025)
    p = np.linspace(0, 2 * np.pi, 256, endpoint=False)
    at = (
        np.stack([np.sin(p), np.cos(p)])[:, None] * bins[None, :, None] * pix / px
        + (len(ps) - 1) / 2
    )
    v = map_coordinates(ps, at, order=3).mean(1)
    return v / v[0]


def kernel(profile, scale):
    y, x = np.mgrid[-18:19, -18:19]
    r = np.hypot(y, x)
    t = np.clip((17 - r) / 6, 0, 1)
    k = np.interp(r * 40 / scale, np.arange(len(profile)), profile) * t * t * (3 - 2 * t)
    return k / k.sum()


def width(k):
    r = k.shape[0] // 2
    v = k[r, r:] / k[r, r]
    return 2 * np.interp(0.5, v[:9][::-1], np.arange(9)[::-1])


def cutouts(im, good, xy, w, rad=24):
    y, x = np.mgrid[-rad : rad + 1, -rad : rad + 1].astype("f")
    for n, (u, v) in enumerate(xy):
        i, j = round(float(u)), round(float(v))
        if min(i, j, im.shape[1] - 1 - i, im.shape[0] - 1 - j) < rad + 2:
            continue
        rect = np.s_[j - rad : j + rad + 1, i - rad : i + rad + 1]
        if not good[rect].all():
            continue
        a, r = im[rect].copy(), np.hypot(x, y)
        outer = a[(r > 2.5 * w) & (r < 3.8 * w)]
        sky = np.median(outer)
        scatter = 1.4826 * np.median(abs(outer - sky))
        a -= sky
        peak = a[r < w].max()
        if peak < 25 * scatter or a[r < 3 * w].max() > peak * 1.02:
            continue
        cx, cy = u - i, v - j
        for _ in range(5):
            h = np.maximum(0, a) * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (0.70 * w * w))
            cx, cy = (h * x).sum() / h.sum(), (h * y).sum() / h.sum()
        if np.hypot(cx - u + i, cy - v + j) > 0.6 * w:
            continue
        r = np.hypot(x - cx, y - cy)
        m = r < 1.3 * w
        yield n, r[m], a[m] / peak


def core_kernels(bands, grid, folder, catalog, dest, pix):
    """Match each STPSF core to real stars. Writes 37 x 37 kernels labelled BANDn."""
    cat = np.load(catalog)
    xy = cat["pos"]
    head, cube = fits.Header({"PIXSCALE": pix}), []
    print("band  stars held_out  model_FWHM scale FWHM  held-out width error before/after")
    for n, band in enumerate(bands):
        im = layers.read(grid / f"{band}.fits")[0]
        good = np.isfinite(im)
        profile = radial(folder, band, pix)
        start, scales = width(kernel(profile, 1)), np.arange(0.65, 1.455, 0.005)
        rows = []
        for i, r, v in cutouts(np.nan_to_num(im), good, xy, start):
            m = np.interp(r[None] * 40 / scales[:, None], np.arange(len(profile)), profile)
            amp = (m * v).sum(1) / (m * m).sum(1)
            e = np.sqrt(((m * amp[:, None] - v) ** 2).sum(1) / (v * v).sum())
            k = e.argmin()
            if 0 < k < len(scales) - 1 and e[k] < 0.21:
                rows.append((i, scales[k], e[k]))
        a = np.array(rows)
        hold = np.arange(len(a)) % 5 == 0
        assert hold.sum() >= 8 and (~hold).sum() >= 30, (band, len(a))
        s = np.median(a[~hold, 1])
        cube.append(kernel(profile, s))
        head[f"BAND{n + 1}"] = band
        print(
            band,
            len(a),
            hold.sum(),
            *np.round(
                [
                    start,
                    s,
                    width(cube[-1]),
                    np.median(abs(a[hold, 1] - 1)),
                    np.median(abs(a[hold, 1] - s)),
                ],
                4,
            ),
            flush=True,
        )
    fits.writeto(dest, np.array(cube, "f4"), head, overwrite=True)
