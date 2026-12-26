"""Propagate the STPSF exit pupils of l483_psf.py to 60 arcsec, as in N159 trial 40.

    STPSF_PATH=... python -m scripts.l483_wide PSF_DIR BAND [BAND ...]

Writes <band>_wide.fits, sampled at 0.0307 arcsec in the detector frame of the model and
scaled to <band>_psf.fits between 2.0 and 5.6 arcsec.
"""

import os
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from astropy.io import fits
from scipy.fft import ifft2
from scipy.ndimage import distance_transform_edt

STEP, SIZE = 0.0307, 4033


def warp(src, ratio, n):
    offset = src.shape[0] // 2 - (n - 1) * 0.5 * ratio
    m = np.float64([[ratio, 0, offset], [0, ratio, offset]])
    return cv.warpAffine(src, m, (n, n), flags=cv.INTER_CUBIC | cv.WARP_INVERSE_MAP)


def build(folder, b):
    ref, h = fits.getdata(folder / f"{b}_psf.fits", header=True)
    short = int(b[1:4]) < 240
    n, nfft = (4096, 8192) if short else (2048, 6144)
    path = Path(os.environ["STPSF_PATH"]) / f"jwst_pupil_RevW_npix{n}.fits.gz"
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
        out += np.float32(weight) * warp(light, STEP / pitch, SIZE)
    # Seven discrete wavelengths leave beads along the far spikes. Average the image over
    # the radial shift between neighbouring wavelengths, as a continuous spectrum would.
    gap = (waves.max() - waves.min()) / 6 / waves.mean()
    mid, whole = (SIZE - 1) / 2, np.zeros_like(out)
    scales = 1 + gap * (np.arange(24) + 0.5 - 12) / 24
    for k in scales:
        m = np.float64([[k, 0, mid - k * mid], [0, k, mid - k * mid]])
        whole += cv.warpAffine(out, m, (SIZE, SIZE), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP) / len(scales)
    out = whole
    wide = cv.GaussianBlur(np.maximum(out, 0), (0, 0), 0.48 * pix / STEP)
    old = cv.GaussianBlur(ref.astype("f"), (0, 0), 0.96) * 4
    test = warp(wide, h["PIXELSCL"] / STEP, len(old))
    y, x = np.indices(old.shape) - (len(old) - 1) * 0.5
    r = np.hypot(x, y) * h["PIXELSCL"]
    use = (r > 2.0) & (r < 5.6)
    gain = np.sum(test[use] * old[use]) / np.sum(test[use] ** 2)
    corr = np.corrcoef(old[use], test[use])[0, 1]
    print(b, "overlap correlation", round(corr, 4), "gain", round(float(gain), 4), flush=True)
    if corr < 0.85 or not 0.65 < gain < 1.45:
        raise ValueError(f"{b}: the wide model does not match the stamp")
    head = fits.Header({"FILTER": b, "PIXELSCL": STEP, "REFCORR": corr, "GAINREF": float(gain)})
    fits.writeto(folder / f"{b}_wide.fits", wide * gain, head, overwrite=True)


if __name__ == "__main__":
    for name in sys.argv[2:]:
        build(Path(sys.argv[1]), name)
