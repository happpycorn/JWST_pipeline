"""Optional MIRI imaging refinement on the unresampled detector grid."""

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

MIRI_SIGMA = 10.0


def _center_scale(x):
    mid = np.median(x)
    return mid, 1.4826 * np.median(abs(x - mid))


def column_residual(image, bad, sigma):
    """Remove smooth structure only while estimating the detector offsets."""
    a = np.asarray(image, dtype="f4")
    keep = np.isfinite(a) & ~bad
    if not keep.any():
        return np.full_like(a, np.nan)
    # Suppress stars and high surface-brightness wings in the scene estimate.
    for _ in range(3):
        center, scatter = _center_scale(a[keep])
        if scatter <= 0:
            break
        keep &= abs(a - center) < 3.5 * scatter
        if not keep.any():
            return np.full_like(a, np.nan)
    weight = gaussian_filter(keep.astype("f4"), sigma, mode="constant")
    blurred = gaussian_filter(
        np.where(keep, a - center, 0).astype("f4"), sigma, mode="constant"
    )
    residual = a - center - blurred / np.maximum(weight, 0.2)
    return np.where(keep & (weight > 0.25), residual, np.nan)


def column_offsets(residual, sigma, min_pixels):
    """Use only supported columns and keep long spatial scales and the pedestal."""
    valid = np.isfinite(residual).sum(0) >= min_pixels
    off = np.zeros(residual.shape[1], dtype="f4")
    if valid.sum() < 12:
        return off
    off[valid] = np.nanmedian(residual[:, valid], axis=0)
    smooth = gaussian_filter1d(off, sigma, mode="constant")
    weight = gaussian_filter1d(valid.astype("f4"), sigma, mode="constant")
    off[valid] -= smooth[valid] / weight[valid]
    off[valid] -= np.mean(off[valid])
    return off


def split_score(residual, min_pixels):
    """Correlation of independent line estimates from opposite detector ends."""
    n = int(len(residual) * 0.42)
    halves = residual[:n], residual[-n:]
    keep = np.logical_and.reduce([np.isfinite(a).sum(0) >= min_pixels for a in halves])
    if keep.sum() < 64:
        return 0.0
    vectors = []
    for a in halves:
        profile = np.nanmedian(a[:, keep], axis=0)
        mid, scale = _center_scale(profile)
        if scale <= 1e-10:
            return 0.0
        vectors.append(np.clip(profile - mid, -4 * scale, 4 * scale))
    return float(np.corrcoef(*vectors)[0, 1])


def miri_offsets(image, bad, sigma=MIRI_SIGMA, min_pixels=128):
    """Estimate narrow, repeatable column structure only. Return zero on weak data."""
    if not np.isfinite(sigma) or sigma <= 0 or min_pixels < 4:
        raise ValueError("Invalid MIRI blur or minimum support")
    if image.ndim != 2 or image.shape != bad.shape:
        raise ValueError("MIRI requires a single image and matching mask")
    residual = column_residual(image, bad, sigma)
    score = split_score(residual, min_pixels // 2)
    correction = column_offsets(residual, sigma, min_pixels)
    # Shrink noisy estimates and avoid changing weakly correlated frames.
    gain = 2 * score / (1 + score) if score > 0.2 else 0.0
    return correction * gain, score
