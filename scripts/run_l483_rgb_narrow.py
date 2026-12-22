"""L483 RGB continuum + narrow/feature constrained nonnegative unmixing.

This is the L483 counterpart of ``run_n159_constrained_nmf.py``.  It replaces
blind four-component NMF with an explicit five-layer model:

    continuum_blue / continuum_mid / continuum_red
    PaA_187_excess / H2_470_excess

The continuum is piecewise linear in wavelength through F115W, F335M, and
F444W.  F200W is retained as an extra continuum constraint beside Pa-alpha.
The Pa-alpha and 4.7 micron templates include the fraction of the line
seen by F200W and F444W, respectively.  Those fractions were calculated from
the official STScI Pandeia 5.0 NIRCam throughput tables using

    response = T(lambda_line) / integral(T(lambda) / lambda d lambda)

and broad/narrow response ratios of 0.05239013 and 0.04218001.

The two excess maps are positive band excesses relative to this continuum
model.  They are useful compositing layers, not calibrated pure-species maps.

Usage:
    jwst_env/bin/python scripts/run_l483_rgb_narrow.py
    jwst_env/bin/python scripts/run_l483_rgb_narrow.py --pattern 'cropped_R_*.fits' \
        --output 06_NMF_with_stars --basis-from 06_NMF
"""

import argparse
import glob
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from core.nmf import _band_weights, _normalize_band_name, _pixel_weights, _project_nnls
from core.pca import _resolve_band_names


TARGET = "L483"
BANDS = ("F115W", "F187N", "F200W", "F335M", "F444W", "F470N")
WAVELENGTHS = np.array((1.154, 1.874, 1.990, 3.365, 4.421, 4.707))
LABELS = (
    "continuum_blue", "continuum_mid", "continuum_red",
    "PaA_187_excess", "H2_470_excess",
)
CONTINUUM_BANDS = (0, 3, 4)
FEATURE_BANDS = (1, 5)
OUTPUT_ANCHORS = CONTINUUM_BANDS + FEATURE_BANDS

# STScI Pandeia 5.0 throughput-derived broad/narrow F_nu response ratios.
PAA_187_LEAK_IN_F200W = 0.05239012613325631
H2_470_LEAK_IN_F444W = 0.0421800099287556


def build_basis(sample):
    """Build the fixed five-column spectral matrix in input intensity units."""
    valid = np.all(np.isfinite(sample) & (sample > 0), axis=0)
    x = sample[:, valid]
    if not x.shape[1]:
        raise ValueError("抽樣區沒有六波段共同有效的正值像素。")
    scales = np.percentile(x, 90.0, axis=1)
    _, sigma = _band_weights(x)

    knots = WAVELENGTHS[list(CONTINUUM_BANDS)]
    continuum = np.zeros((len(BANDS), 3), dtype=np.float64)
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

    w = np.zeros((len(BANDS), len(LABELS)), dtype=np.float64)
    w[:, :3] = continuum * scales[list(CONTINUUM_BANDS)][None, :]
    w[1, 3] = scales[1]
    w[2, 3] = PAA_187_LEAK_IN_F200W * scales[1]
    w[5, 4] = scales[5]
    w[4, 4] = H2_470_LEAK_IN_F444W * scales[5]
    return w, sigma, scales, int(valid.sum())


def _stretch(plane, low=1.0, high=99.7):
    values = plane[np.isfinite(plane)]
    lo, hi = np.percentile(values, (low, high))
    linear = np.clip((plane - lo) / max(hi - lo, 1e-30), 0.0, 1.0)
    return np.arcsinh(8.0 * np.nan_to_num(linear)) / np.arcsinh(8.0)


def save_previews(planes, output, stride=4):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from PIL import Image

    sampled = [np.asarray(p[::stride, ::stride], dtype=np.float32) for p in planes]
    fig, axes = plt.subplots(2, 3, figsize=(15, 10), constrained_layout=True)
    for ax, label, plane in zip(axes.flat, LABELS, sampled):
        ax.imshow(_stretch(plane), origin="lower", cmap="gray", vmin=0, vmax=1)
        ax.set_title(label)
        ax.axis("off")
    for ax in axes.flat[len(LABELS):]:
        ax.axis("off")
    fig.savefig(output / "rgb_narrow_components.png", dpi=120)
    plt.close(fig)

    rgb = np.stack((_stretch(sampled[2]), _stretch(sampled[1]), _stretch(sampled[0])), axis=-1)
    Image.fromarray(np.uint8(np.round(np.clip(rgb, 0, 1) * 255)), "RGB").save(
        output / "continuum_rgb_preview.png"
    )


def _resolve_basis_path(base, basis_from):
    path = Path(basis_from)
    if not path.is_absolute():
        path = base / path
    if path.is_dir():
        path = path / "model_basis.npz"
    if not path.is_file():
        raise FileNotFoundError(f"找不到 RGB＋窄波基底：{path}")
    return path


def _load_basis(path):
    with np.load(path, allow_pickle=False) as saved:
        bands = tuple(str(x) for x in saved["bands"])
        labels = tuple(str(x) for x in saved["labels"])
        if bands != BANDS or labels != LABELS:
            raise ValueError(
                "基底波段或成分不符合 L483 正式 RGB＋窄波模型：\n"
                f"  bands={bands}\n  labels={labels}"
            )
        w = np.asarray(saved["W"], dtype=np.float64)
        sigma = np.asarray(saved["sigma"], dtype=np.float64)
        scales = np.asarray(saved["band_scales"], dtype=np.float64)
        n_sample = int(saved["sample_pixels"])
        trained_stride = int(saved["sample_stride"])
    if w.shape != (len(BANDS), len(LABELS)) or sigma.shape != (len(BANDS),):
        raise ValueError(f"基底矩陣尺寸不正確：W={w.shape}, sigma={sigma.shape}")
    return w, sigma, scales, n_sample, trained_stride


def run(target=TARGET, input_dir="Work", pattern="starless_cropped_R_*.fits",
        output="08_RGB_Narrow", sample_stride=8, chunk_rows=100, project_iters=250,
        basis_from=None, rel_floor=0.08):
    base = Path(config.ROOT_DIR) / target
    source = Path(input_dir)
    if not source.is_absolute():
        source = base / source
    destination = Path(output)
    if not destination.is_absolute():
        destination = base / destination
    if destination.exists():
        raise FileExistsError(f"輸出目錄已存在，拒絕覆寫：{destination}")

    paths = [Path(p) for p in sorted(glob.glob(str(source / pattern)))]
    if len(paths) != len(BANDS):
        raise ValueError(f"需要六個輸入波段，但 {source}/{pattern} 找到 {len(paths)} 個。")
    found = tuple(_normalize_band_name(x) for x in _resolve_band_names(paths, source))
    if found != BANDS:
        raise ValueError(f"輸入波段順序不符：預期 {BANDS}，實際 {found}")

    destination.mkdir(parents=True)
    hdus = [fits.open(path, memmap=True) for path in paths]
    try:
        shape = hdus[0][0].data.shape
        if any(h[0].data.shape != shape for h in hdus):
            raise ValueError("六個輸入波段的畫布尺寸不一致。")
        basis_path = None
        if basis_from:
            basis_path = _resolve_basis_path(base, basis_from)
            w, sigma, scales, n_sample, trained_stride = _load_basis(basis_path)
            print(f"沿用無星圖基底：{basis_path}", flush=True)
        else:
            sample = np.stack([
                np.asarray(h[0].data[::sample_stride, ::sample_stride], dtype=np.float64)
                for h in hdus
            ])
            w, sigma, scales, n_sample = build_basis(sample)
            trained_stride = sample_stride
        np.savez(
            destination / "model_basis.npz", W=w, sigma=sigma, band_scales=scales,
            bands=BANDS, labels=LABELS, wavelengths=WAVELENGTHS,
            continuum_knots=WAVELENGTHS[list(CONTINUUM_BANDS)],
            sample_stride=trained_stride, sample_pixels=n_sample,
            project_iters=project_iters,
            rel_floor=rel_floor,
            line_leakage=np.array((PAA_187_LEAK_IN_F200W, H2_470_LEAK_IN_F444W)),
            basis_source=str(basis_path) if basis_path else "trained_from_this_output",
        )
        print(f"樣本 {n_sample:,} 像素；完整畫布 {shape[1]} x {shape[0]}", flush=True)
        print("第 90 百分位尺度：", dict(zip(BANDS, scales)), flush=True)

        with tempfile.TemporaryDirectory(prefix="l483_rgb_narrow_") as tmp:
            planes = [
                np.memmap(Path(tmp) / f"layer_{j}.dat", dtype=np.float32,
                          mode="w+", shape=shape)
                for j in range(len(LABELS))
            ]
            n_projected = 0
            for y0 in range(0, shape[0], chunk_rows):
                y1 = min(y0 + chunk_rows, shape[0])
                block = np.stack([
                    np.asarray(h[0].data[y0:y1], dtype=np.float64) for h in hdus
                ])
                valid = np.all(np.isfinite(block) & (block > 0), axis=0)
                for plane in planes:
                    plane[y0:y1] = np.nan
                if valid.any():
                    v = block[:, valid]
                    weights = _pixel_weights(v, sigma, rel_floor)
                    hcoef = _project_nnls(v, w, weights, n_iter=project_iters)
                    for j, plane in enumerate(planes):
                        layer = plane[y0:y1]
                        layer[valid] = (hcoef[j] * w[OUTPUT_ANCHORS[j], j]).astype(np.float32)
                        plane[y0:y1] = layer
                    n_projected += int(valid.sum())
                print(f"  投影 {y1}/{shape[0]} 列；有效像素 {n_projected:,}", flush=True)

            for plane in planes:
                plane.flush()
            products = []
            for j, label in enumerate(LABELS):
                header = hdus[0][0].header.copy()
                header["FILTER"] = "MULTIBAND"
                header["NMFROLE"] = label
                header["NMFITER"] = project_iters
                header["NMFNPIX"] = n_projected
                header.add_history("L483 RGB + narrow constrained nonnegative unmixing")
                header.add_history("Continuum knots: F115W, F335M, F444W")
                header.add_history("Features are positive excess above the continuum model")
                path = destination / f"{label}.fits"
                fits.writeto(path, np.asarray(planes[j]), header, overwrite=False)
                products.append(path)
                print(f"  儲存 {path.name}", flush=True)
            save_previews(planes, destination)

        (destination / "model_report.txt").write_text(
            "L483 RGB continuum + narrow constrained nonnegative unmixing\n"
            f"Input: {source} ({pattern})\n"
            f"Canvas: {shape[1]} x {shape[0]}\n"
            f"Pixels projected: {n_projected}\n"
            f"Basis: {'reused from ' + str(basis_path) if basis_path else 'trained from this input'}\n"
            f"Sample stride: {trained_stride}; sample pixels: {n_sample}\n"
            f"Project iterations: {project_iters}\n"
            f"Relative-error floor: {rel_floor}\n"
            "Continuum RGB knots: F115W F335M F444W, piecewise linear in wavelength.\n"
            "F200W is an additional continuum constraint beside F187N.\n"
            "Narrow feature columns: PaA/F187N and H2/F470N.\n"
            f"Pa-alpha relative response in F200W: {PAA_187_LEAK_IN_F200W:.8f}\n"
            f"H2 4.6947 micron relative response in F444W: {H2_470_LEAK_IN_F444W:.8f}\n"
            "Leakage calculated from official STScI Pandeia 5.0 throughput FITS files.\n"
            "Output planes are in input Siril intensity units.\n"
            "Feature maps are positive excesses, not calibrated pure-species maps.\n"
            "The spectral matrix and scaling are saved in model_basis.npz.\n"
        )
        print(f"完成：{destination}")
        return destination
    finally:
        for hdu in hdus:
            hdu.close()


def main():
    ap = argparse.ArgumentParser(description="L483 RGB continuum + narrow-band constrained unmixing")
    ap.add_argument("--target", default=TARGET)
    ap.add_argument("--input", default="Work")
    ap.add_argument("--pattern", default="starless_cropped_R_*.fits")
    ap.add_argument("--output", default="08_RGB_Narrow")
    ap.add_argument("--basis-from", default=None,
                    help="沿用無星圖輸出的 model_basis.npz；含星圖正式投影時使用")
    ap.add_argument("--sample-stride", type=int, default=8)
    ap.add_argument("--chunk-rows", type=int, default=100)
    ap.add_argument("--project-iters", type=int, default=250)
    ap.add_argument("--rel-floor", type=float, default=0.08)
    args = ap.parse_args()
    if min(args.sample_stride, args.chunk_rows, args.project_iters, args.rel_floor) <= 0:
        ap.error("stride、chunk rows 與 iterations 都必須是正整數。")
    run(args.target, args.input, args.pattern, args.output,
        args.sample_stride, args.chunk_rows, args.project_iters, args.basis_from,
        args.rel_floor)


if __name__ == "__main__":
    main()
