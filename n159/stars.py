"""The 54F star model. Geometry is in unrotated output pixels, in top-down order."""

import ctypes as ct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter, percentile_filter

BANDS = ("F115W", "F140M", "F210M", "F300M", "F360M", "F460M")
SCALE = np.float32([1, 1.0329852, 0.715063, 0.31725103, 0.2186757, 0.13882628])
WEIGHTS = np.array([0.15, 0.15, 0.3, 0.125, 0.125, 0.15])
WIDTH, HEIGHT = 10400, 11616
FULL = (0, 0, WIDTH, HEIGHT)


def catalog(data):
    """Map V5.1 measurements to x, y, amplitude and tint in renderer units."""
    pos = data["pos"]
    core = np.maximum(data["core"], 0)
    wing = np.maximum(data["wing"], 0)
    if (
        core.shape != wing.shape
        or core.shape != (len(pos), 6)
        or pos.shape != (len(pos), 2)
    ):
        raise ValueError("Expected N×2 positions and N×6 core and wing arrays")
    signal = (core + 1450 * wing**3 / (wing**2 + 800**2)) / SCALE
    light = signal @ WEIGHTS
    cool = signal[:, :2].mean(1)
    warm = 0.58 * signal[:, 2] + 0.42 * signal[:, 3:].mean(1)
    tint = np.tanh(1.45 * (warm - 1.15 * cool) / (warm + 1.15 * cool + 200))
    points = np.c_[pos, light / 11, tint]
    # Keep the original sort order so the float32 accumulation remains reproducible.
    return np.ascontiguousarray(points[np.argsort(points[:, 1])], dtype=np.float64)


def profile(patch):
    """Recover the radial envelope and folded residuals of the Simple V2 blue star."""
    if patch.shape != (3, 340, 340) or not np.isfinite(patch).all():
        raise ValueError("Expected a finite 340 × 340 RGB reference patch")
    a = patch.astype("f")
    m = (a[0] + 12 * a[1]) / 13
    r = np.arange(0, 150, 0.5)
    angles = np.deg2rad(np.arange(0, 360, 0.25))
    z = np.outer(np.exp(1j * angles), r)
    v = cv.remap(
        m, (170 + z.real).astype("f"), (169.62 + z.imag).astype("f"), cv.INTER_LINEAR
    )
    # Reduce the contribution of neighbours and rays to the common profile.
    v = percentile_filter(v, 30, size=(5, 3), mode="nearest")
    bg = np.percentile(v, 45, axis=0)
    env = np.minimum.accumulate(gaussian_filter(bg, 2))
    high = gaussian_filter(v - bg, (1, 2), mode=("wrap", "nearest"))
    h = np.clip(high, -0.11, 0.125)
    h -= gaussian_filter(h, (2, 17), mode=("wrap", "nearest")) * 0.65
    tex = np.median(h.reshape(6, 240, -1), axis=0)
    return np.ascontiguousarray(tex, dtype="f"), np.ascontiguousarray(env, dtype="f")


def compile_model():
    """Load a private shared object. Linux keeps the mapping after unlink."""
    with TemporaryDirectory(prefix="n159-") as tmp:
        so = Path(tmp) / "render.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-march=native",
                "-fopenmp",
                "-ffast-math",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("render.cpp")),
                "-o",
                str(so),
            ],
            check=True,
        )
        fun = ct.CDLL(str(so)).render
    fun.restype = None
    floats = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    fun.argtypes = [
        floats,
        *([ct.c_int] * 4),
        np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS"),
        ct.c_int,
        floats,
        floats,
        ct.c_int,
    ]
    return fun


def check_rect(rect):
    x, y, w, h = rect
    if not (0 <= x < x + w <= WIDTH and 0 <= y < y + h <= HEIGHT):
        raise ValueError(f"Crop must fit inside {WIDTH} × {HEIGHT}")


def render(points, texture, envelope, rect=FULL, threads=12):
    """Render all sources intersecting a rectangle, including off-canvas rays."""
    check_rect(rect)
    x, y, w, h = rect
    if threads < 1 or threads > 256:
        raise ValueError("Set threads between 1 and 256")
    if (
        texture.shape != (240, 300)
        or envelope.shape != (300,)
        or points.ndim != 2
        or points.shape[1] != 4
    ):
        raise ValueError("Invalid 54F lookup table or point array dimensions")
    if not all(np.isfinite(v).all() for v in (points, texture, envelope)):
        raise ValueError("Non-finite star model inputs")
    if (
        np.any(np.abs(points[:, :2]) > 1e6)
        or np.any(points[:, 2] < 0)
        or np.any(points[:, 2] > 1e9)
        or np.any(np.abs(points[:, 3]) > 1)
    ):
        raise ValueError("Coordinates, amplitude or tint outside model range")
    out = np.zeros((h, w, 2), "f")
    compile_model()(out, w, h, x, y, points, len(points), texture, envelope, threads)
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
    """Screen stretched RGB planes and return top-down RGB16."""
    if sky.shape != (3, *lc.shape[:2]) or lc.shape[2:] != (2,):
        raise ValueError("Sky and star layers must share the same footprint")
    a = sky.astype("f")
    a += (1 - a) * stretch(lc)
    if not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
        raise ValueError("Invalid display pixel")
    return np.uint16(a.transpose(1, 2, 0) * 65535 + 0.5)
