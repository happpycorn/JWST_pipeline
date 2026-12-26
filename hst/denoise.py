"""Multiscale denoising of one band, with noise from two independent halves.

The result is for display. Nothing comes from other bands."""

import cv2
import numpy as np


def smooth(a, s):
    mask = np.isfinite(a)

    def k(z):
        return cv2.GaussianBlur(z, (0, 0), s)

    return k(np.nan_to_num(a)) / np.maximum(0.001, k(mask.astype("f4")))


def box(a, r):
    return cv2.blur(a, (2 * r + 1, 2 * r + 1))


def blur(a, s):
    if s < 5:
        return cv2.GaussianBlur(a, (0, 0), s)
    # Approximate a wide Gaussian with three box passes.
    r = int(s)
    return box(box(box(a, r), r), r)


def reduce(a, delta, pc, weight, detail=1.0):
    """delta: half difference. pc: weight share of the noisier camera. detail: threshold,
    lower keeps more."""
    valid = np.isfinite(a)
    trust = np.clip(np.sqrt(np.maximum(weight, 0) / 0.16), 0, 1)
    trust = cv2.GaussianBlur(trust, (0, 0), 1.25)
    # Downweight outliers where only a strongly tapered rim was observed.
    weighted = np.where(valid, a, 0) * trust
    coarse = blur(weighted, 5) / np.maximum(blur(trust * valid, 5), 0.001)
    # Limit spikes on tapered seams without wiping out all texture.
    v = np.where(
        valid,
        coarse
        + np.clip(a - coarse, -(3 + pc * 2), 3 + pc * 2) * (1 - trust)
        + trust * (a - coarse),
        coarse,
    )
    native = 1 - 0.42 * pc
    d = np.where(np.isfinite(delta), delta, smooth(delta, 3))
    d = np.nan_to_num(d)
    difference = blur(d, 1.25) - blur(d, 5)
    out = np.zeros_like(v)
    # Estimate spatially varying noise from the split difference and limit
    # the underestimate due to shared rejection flags with a local noise floor.
    for i, (s, threshold) in enumerate(
        [(1.3, 3.6), (2.4, 3.5), (4.3, 3.2), (7.8, 2.85), (14, 2.4), (24, 1.8)]
    ):
        nxt = blur(v, s)
        err = blur(d, s)
        band = v - nxt
        res = d - err
        win = max(15, round(s * 3))
        scatter = 1.253 * box(np.minimum(abs(res), 2.5), win)
        typical = 1.253 * box(np.minimum(abs(band), 2.5), win)
        noise = np.maximum(scatter, 0.82 * np.minimum(typical, scatter * 2.0))
        noise = np.maximum(noise, 0.01) * (1 + 0.45 * (1 - trust))
        power = blur(np.minimum(abs(band) / noise, 12) ** 2, max(0.9, s * 0.56))
        threshold *= detail
        mask = np.clip((np.sqrt(power) - threshold * 0.74) / (threshold * 0.8), 0, 1)
        mask = blur(mask * mask * (3 - 2 * mask), max(0.85, s * 0.4))
        # Preserve high-significance compact features, taper noise in the outskirts.
        keep = np.clip((np.abs(band) / noise - 3.5) / 3.5, 0, 1)
        mask = np.maximum(mask, keep) * np.sqrt(trust)
        if i < 4:
            # Require spatial support at a second scale for extreme deviations.
            broader = blur(nxt, 3 * s)
            contrast = np.abs(nxt - broader) / np.maximum(noise, 0.015)
            support = blur(np.clip((contrast - 1.4) / 3.6, 0, 1), max(1, s * 0.6))
            mask *= 0.12 + 0.88 * support
        floor = (
            (0.076 if i < 3 else 0.23)
            * native
            * (0.82 + 0.18 * trust)
            * np.clip(0.82 / detail, 0.6, 1.25)
        )
        out += band * (mask + (1 - mask) * floor)
        v, d = nxt, err
    out += v
    # Only restore native high-contrast detail around significant F336W peaks.
    # Detection uses the stack itself and never a color guide or catalog.
    local = np.where(valid, a, coarse)
    peak = blur(local, 1.25) - blur(local, 5)
    sigma = np.maximum(1.253 * box(np.minimum(abs(difference), 2.5), 22), 0.25)
    sigma = np.maximum(sigma, 0.32 + 0.44 * pc)
    sig = peak / sigma
    protect = np.clip((sig - 7) / 6, 0, 1) * trust
    protect = cv2.dilate(protect, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    protect = blur(protect, 1.6) * trust
    out += protect * (local - out)
    out[~valid] = np.nan
    return out


def wf_noise(rows, noisy):
    """Usual noise of the layers outside the camera for which `noisy(name)`."""
    return float(np.median([r["noise"] for r in rows if not noisy(r["name"])]))


def scaled(a, d, pc, w, scale, detail):
    """`reduce` for a band whose noise is `scale` times that of the band it was tuned on."""
    return reduce(a / scale, d / scale, pc, w * scale**2, detail) * scale


def compensate(original, display, weight):
    """Give back the broad light that denoising removed."""
    # Estimate the broad component of the residual with normalized weights.
    # A feathered detector rim should not control the local mean.
    ok = np.isfinite(original) & np.isfinite(display) & (weight > 0)
    use = np.where(ok, np.minimum(weight / 0.3, 1), 0).astype("f4")
    residual = np.where(ok, original - display, 0) * use
    den = blur(use, 14)
    return np.where(ok, display + blur(residual, 14) / np.maximum(den, 0.15), np.nan)
