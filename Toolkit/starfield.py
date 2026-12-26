"""Draw a synthetic star layer with one measured star profile (N159 version 54F).

Positions are zero-based pixels from the top left. The profile has a common radial
envelope, a folded diffraction texture and four long axes. This is a display layer,
not photometry.
"""

from pathlib import Path

import numpy as np

from .native import kernel

DATA = Path(__file__).parent / "data"
# Weight and scale of the six bands that set brightness and tint, short to long.
WEIGHTS = np.array([0.15, 0.15, 0.30, 0.125, 0.125, 0.15])
SCALE = np.array([1, 1.0329852, 0.715063, 0.31725103, 0.2186757, 0.13882628], "f4")
FIRST_AXIS = 29.15  # Degrees anticlockwise on the picture where the texture was measured.


def amplitude(core, wing, scale=SCALE):
    """Brightness and tint in renderer units from N by 6 core and wing sums."""
    core, wing = np.maximum(core, 0), np.maximum(wing, 0)
    signal = (core + 1450 * wing**3 / (wing**2 + 800**2)) / scale
    light = signal @ WEIGHTS
    cool = signal[:, :2].mean(1)
    warm = 0.58 * signal[:, 2] + 0.42 * signal[:, 3:].mean(1)
    return light / 11, np.tanh(1.45 * (warm - 1.15 * cool) / (warm + 1.15 * cool + 200))


def catalog(pos, light, tint):
    """Rows of x, y, brightness and tint. The y order fixes the float32 sums."""
    rows = np.c_[pos, light, tint]
    return np.ascontiguousarray(rows[np.argsort(rows[:, 1])], dtype=np.float64)


def render(points, rect, first_axis=FIRST_AXIS, threads=12):
    """Light and light times tint inside x, y, width, height. Rays may start outside."""
    x, y, w, h = rect
    if points.ndim != 2 or points.shape[1] != 4 or not np.isfinite(points).all():
        raise ValueError("Expected finite rows of x, y, brightness and tint")
    if (
        (abs(points[:, :2]) > 1e6).any()
        or (points[:, 2] < 0).any()
        or (points[:, 2] > 1e9).any()
        or (abs(points[:, 3]) > 1).any()
    ):
        raise ValueError("Position, brightness or tint outside the model range")
    if min(w, h) < 1 or not 1 <= threads <= 256:
        raise ValueError("Give a positive canvas and 1 to 256 threads")
    texture = np.load(DATA / "star_texture.npy")
    envelope = np.load(DATA / "star_envelope.npy")
    out = np.zeros((h, w, 2), "f4")
    draw = kernel("stars", "render")
    points = np.ascontiguousarray(points, "f8")
    flat = out.reshape(-1)
    draw(
        flat,
        w,
        h,
        x,
        y,
        points.reshape(-1),
        len(points),
        texture.reshape(-1),
        envelope,
        first_axis,
        threads,
    )
    return out


def stretch(lc):
    """Apply the same asinh stretch and highlight desaturation as Simple V2."""
    l, c = lc.transpose(2, 0, 1)
    # Keep both unit conversions to match the reference RGB float32 rounding.
    p = np.stack([l + 0.36 * c, l - 0.03 * c, l - 0.39 * c]) * 1e-6 * 1e6
    light = (p[0] + 12 * p[1]) / 13
    star = np.clip(np.arcsinh(light / 15) / 5, 0, 1)
    fac = (1 - star**2) / np.maximum(light, 1e-6)
    return np.clip(star * (1 + (p - light) * fac), 0, 1)


def composite(sky, lc):
    """Screen the stars over a stretched RGB sky and return RGB16, both top row first."""
    if sky.shape != (3, *lc.shape[:2]) or lc.shape[2:] != (2,):
        raise ValueError("Sky and star layers must share the same footprint")
    a = sky.astype("f")
    a += (1 - a) * stretch(lc)
    if not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
        raise ValueError("Invalid display pixel")
    return np.uint16(a.transpose(1, 2, 0) * 65535 + 0.5)
