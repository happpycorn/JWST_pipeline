"""Compile the C++ kernels in `cpp/` on first use and keep them for this process."""

import ctypes
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

I, F, D = ctypes.c_int, ctypes.c_float, ctypes.c_double
F4, F8, U2 = (np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS") for t in ("f4", "f8", "u2"))
SIGNATURES = {
    ("stars", "render"): [F4, I, I, I, I, F8, I, F4, F4, D, I],
    ("wings", "add"): [F4, I, I, F4, I, F4, I],
    ("tone", "disc"): [U2, F4, F4, I, I, I, F, F, I],
    ("tone", "spline"): [F4, F4, I, I, I, I],
}
# The tone kernels keep strict arithmetic so their results stay reproducible.
FLAGS = {"stars": ["-ffast-math"], "wings": ["-ffast-math"], "tone": []}


@lru_cache(maxsize=None)
def library(name):
    source = Path(__file__).parent / "cpp" / f"{name}.cpp"
    with TemporaryDirectory(prefix="toolkit-") as tmp:
        out = Path(tmp) / f"{name}.so"
        command = ["g++", "-std=c++17", "-O3", "-march=native", "-fopenmp", *FLAGS[name]]
        subprocess.run([*command, "-shared", "-fPIC", str(source), "-o", str(out)], check=True)
        return ctypes.CDLL(str(out))  # Linux keeps the mapping after the file is gone.


def kernel(name, function):
    call = getattr(library(name), function)
    call.argtypes, call.restype = SIGNATURES[name, function], None
    return call
