"""N159 cropped-starless six-layer, nonnegative *constrained* unmixing trial.

Three piecewise-linear continuum weights span F115W, F300M, and F460M.
Three additional nonnegative weights describe the F212N, F335M, and F470N
features. The H2 line templates also include their calculated response in
the overlapping F210M and F460M filters. The resulting feature maps mean
band excess above this explicit continuum model, not chemically proven
pure species maps.

The fixed spectral matrix is scaled from the input's 90th-percentile signal
without centering; all output FITS planes are restored to the input intensity
units. This script uses the existing weighted, nonnegative projection solver.
"""

from pathlib import Path
import tempfile

import numpy as np
from astropy.io import fits

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from core.nmf import _band_weights, _pixel_weights, _project_nnls


TARGET = Path(config.ROOT_DIR) / "Proposal 5114"
INPUT = TARGET / "Work"
OUTPUT = TARGET / "08_ConstrainedNMF_cropped_trial1"
LABELS = (
    "continuum_blue", "continuum_mid", "continuum_red",
    "H2_212_excess", "PAH_335_excess", "line_470_excess",
)
BANDS = ("F115W", "F140M", "F210M", "F212N", "F300M",
         "F335M", "F360M", "F470N", "F460M")
WAVELENGTHS = np.array((1.154, 1.404, 2.093, 2.120, 2.996,
                        3.365, 3.621, 4.707, 4.624))
FEATURE_BANDS = (3, 5, 7)
SAMPLE_STRIDE = 8
CHUNK_ROWS = 100
PROJECT_ITERS = 200
# Relative *filter-averaged F_nu* response at the line wavelengths, calculated
# from official STScI Pandeia 5.0 NIRCam filter transmission FITS files:
# https://ssb.stsci.edu/trds/pandeia/pandeia_jwst_release_5.0/nircam/filters/
# response(filter) = T(lambda_line) / integral[T(lambda)/lambda] d lambda.
# q = response(medium) / response(narrow), using 2.1218 and 4.6947 microns.
H2_212_LEAK_IN_F210M = 0.12659435227839202
H2_470_LEAK_IN_F460M = 0.2137845027006984


def build_basis(sample):
    valid = np.all(np.isfinite(sample) & (sample > 0), axis=0)
    x = sample[:, valid]
    scales = np.percentile(x, 90.0, axis=1)
    _, sigma = _band_weights(x)
    knots = WAVELENGTHS[[0, 4, 8]]
    continuum = np.zeros((len(BANDS), 3))
    for i, wavelength in enumerate(WAVELENGTHS):
        if wavelength <= knots[0]:
            continuum[i, 0] = 1.0
        elif wavelength < knots[1]:
            t = (wavelength - knots[0]) / (knots[1] - knots[0])
            continuum[i, :2] = (1 - t, t)
        elif wavelength < knots[2]:
            t = (wavelength - knots[1]) / (knots[2] - knots[1])
            continuum[i, 1:] = (1 - t, t)
        else:
            continuum[i, 2] = 1.0
    w = np.zeros((len(BANDS), len(LABELS)))
    w[:, :3] = continuum * scales[[0, 4, 8]][None, :]
    for j, i in enumerate(FEATURE_BANDS, 3):
        w[i, j] = scales[i]
    w[2, 3] = H2_212_LEAK_IN_F210M * scales[3]
    w[8, 5] = H2_470_LEAK_IN_F460M * scales[7]
    return w, sigma, scales, int(valid.sum())


def main():
    paths = [INPUT / f"cropped_starless_R_{i:05d}.fits" for i in range(1, 10)]
    if any(not path.is_file() for path in paths):
        raise FileNotFoundError("Missing one or more cropped starless inputs")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    products = [OUTPUT / f"{label}.fits" for label in LABELS]
    if any(path.exists() for path in products):
        raise FileExistsError("One or more output FITS already exists; refusing overwrite")
    hdus = [fits.open(path, memmap=True) for path in paths]
    try:
        shape = hdus[0][0].data.shape
        if any(h[0].data.shape != shape for h in hdus):
            raise ValueError("Input shapes disagree")
        sample = np.stack([np.asarray(h[0].data[::SAMPLE_STRIDE, ::SAMPLE_STRIDE],
                                       dtype=np.float64) for h in hdus])
        w, sigma, scales, n_sample = build_basis(sample)
        np.savez(OUTPUT / "model_basis.npz", W=w, sigma=sigma,
                 band_scales=scales, bands=BANDS, labels=LABELS,
                 wavelengths=WAVELENGTHS, continuum_knots=WAVELENGTHS[[0, 4, 8]],
                 sample_stride=SAMPLE_STRIDE, sample_pixels=n_sample,
                 project_iters=PROJECT_ITERS,
                 line_leakage=np.array((H2_212_LEAK_IN_F210M, H2_470_LEAK_IN_F460M)))
        print(f"Sampled {n_sample:,} pixels; full canvas {shape[1]} x {shape[0]}", flush=True)
        print("90th-percentile band scales:", dict(zip(BANDS, scales)), flush=True)
        with tempfile.TemporaryDirectory(prefix="n159_constrained_nmf_") as tmp:
            planes = [np.memmap(Path(tmp) / f"layer_{j}.dat", dtype=np.float32,
                                mode="w+", shape=shape) for j in range(len(LABELS))]
            n_projected = 0
            n_zero_212 = 0
            for y0 in range(0, shape[0], CHUNK_ROWS):
                y1 = min(y0 + CHUNK_ROWS, shape[0])
                block = np.stack([np.asarray(h[0].data[y0:y1], dtype=np.float64)
                                  for h in hdus])
                # F212N zeros are clipped negatives, not a missing whole pixel.
                # Keep other eight bands; ignore F212N in the fit at those pixels.
                valid = np.all(np.isfinite(block), axis=0)
                valid &= np.all(block[[i for i in range(len(BANDS)) if i != 3]] > 0, axis=0)
                for plane in planes:
                    plane[y0:y1] = np.nan
                if valid.any():
                    v = block[:, valid]
                    weights = _pixel_weights(v, sigma, 0.08)
                    zero_212 = v[3] <= 0
                    weights[3, zero_212] = 0.0
                    h = _project_nnls(v, w, weights, n_iter=PROJECT_ITERS)
                    for j, plane in enumerate(planes):
                        layer = plane[y0:y1]
                        layer[valid] = (h[j] * w[[0, 4, 8, 3, 5, 7][j], j]).astype(np.float32)
                        if j == 3:
                            bad = np.zeros(valid.shape, dtype=bool)
                            bad[valid] = zero_212
                            layer[bad] = np.nan
                        plane[y0:y1] = layer
                    n_projected += int(valid.sum())
                    n_zero_212 += int(zero_212.sum())
                print(f"Projected {y1}/{shape[0]} rows", flush=True)
            for plane in planes:
                plane.flush()
            for j, (label, path) in enumerate(zip(LABELS, products)):
                header = hdus[0][0].header.copy()
                header["FILTER"] = "MULTIBAND"
                header["NMFROLE"] = label
                header["NMFITER"] = PROJECT_ITERS
                header["NMFNPIX"] = n_projected
                header.add_history("Six-layer constrained nonnegative unmixing trial")
                header.add_history("Continuum knots: F115W, F300M, F460M")
                header.add_history("Features are relative to the three-knot continuum")
                header.add_history("H2 templates include F210M/F460M line leakage")
                fits.writeto(path, np.asarray(planes[j]), header, overwrite=False)
                print(f"Saved {path}", flush=True)
        report = OUTPUT / "model_report.txt"
        report.write_text(
            "N159 cropped-starless six-layer constrained nonnegative unmixing trial\n"
            f"Canvas: {shape[1]} x {shape[0]}\n"
            f"Pixels projected: {n_projected}\n"
            f"F212N clipped-zero pixels ignored for H2: {n_zero_212}\n"
            f"Sample stride: {SAMPLE_STRIDE}; sample pixels: {n_sample}\n"
            f"Project iterations: {PROJECT_ITERS}\n"
            "Continuum knots: F115W F300M F460M, piecewise linear in wavelength.\n"
            "Feature columns peak at F212N F335M F470N.\n"
            f"H2 2.1218 micron relative response in F210M: {H2_212_LEAK_IN_F210M:.8f}\n"
            f"H2 4.6947 micron relative response in F460M: {H2_470_LEAK_IN_F460M:.8f}\n"
            "Leakage calculated from STScI Pandeia 5.0 NIRCam throughput FITS files.\n"
            "Output planes use input Siril intensity units; multiply by 65535 to match 05_Aligned.\n"
            "Feature maps are positive excess relative to this continuum model, not pure species.\n"
            "F212N and F470N excess maps retain mosaic/background structure.\n"
            "The spectral matrix and band scaling are saved in model_basis.npz.\n"
        )
        print(f"Saved {report}", flush=True)
    finally:
        for h in hdus:
            h.close()


if __name__ == "__main__":
    main()
