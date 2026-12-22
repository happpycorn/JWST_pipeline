"""Proposal 5114 / N159 RGB continuum + feature constrained unmixing.

The original four-component blind NMF did not identify four physical species:
it used the nominal H2/PAH/4.7 micron columns to absorb spatially varying
continuum colours. This target therefore uses an explicit six-layer model:

    continuum_blue / continuum_mid / continuum_red
    H2_212_excess / PAH_335_excess / line_470_excess

The three continuum columns are piecewise linear in wavelength through F115W,
F300M, and F460M. The feature columns are fixed at F212N, F335M, and F470N;
the two H2 candidates include their throughput-derived leakage into F210M and
F460M. Coefficients are fitted with weighted nonnegative least squares.

The feature maps are positive band excesses relative to this continuum model,
not calibrated abundance maps or proof of a molecular identification.

The spectral shapes are fixed, not learned by NMF. The high-quality crop only
sets band scales and the robust sigma used by the weighted fit. For a later
full-frame starless projection, reuse that saved matrix and take coverage from
the corresponding original R_*.fits sequence: StarNet can fill pixels that
had no observation. Validate the weak F212N/F470N feature identifications
before treating a full-frame projection as a physical line map.
"""

import argparse
import glob
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from core.nmf import _band_weights, _normalize_band_name, _pixel_weights, _project_nnls
from core.pca import _resolve_band_names


TARGET = "Proposal 5114"
BANDS = ("F115W", "F140M", "F210M", "F212N", "F300M",
         "F335M", "F360M", "F470N", "F460M")
WAVELENGTHS = np.array((1.154, 1.404, 2.093, 2.120, 2.996,
                        3.365, 3.621, 4.707, 4.624))
LABELS = (
    "continuum_blue", "continuum_mid", "continuum_red",
    "H2_212_excess", "PAH_335_excess", "line_470_excess",
)
CONTINUUM_BANDS = (0, 4, 8)
FEATURE_BANDS = (3, 5, 7)
OUTPUT_ANCHORS = CONTINUUM_BANDS + FEATURE_BANDS

# STScI Pandeia 5.0 throughput-derived medium/narrow F_nu response ratios.
H2_212_LEAK_IN_F210M = 0.12659435227839202
H2_470_LEAK_IN_F460M = 0.2137845027006984


def build_basis(sample):
    """Scale the fixed six-column spectral matrix using the input crop."""
    valid = np.all(np.isfinite(sample) & (sample > 0), axis=0)
    x = sample[:, valid]
    if not x.shape[1]:
        raise ValueError("抽樣區沒有九波段共同有效的正值像素。")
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
    w[3, 3] = scales[3]
    w[2, 3] = H2_212_LEAK_IN_F210M * scales[3]
    w[5, 4] = scales[5]
    w[7, 5] = scales[7]
    w[8, 5] = H2_470_LEAK_IN_F460M * scales[7]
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
    fig.savefig(output / "rgb_feature_components.png", dpi=120)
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
        raise FileNotFoundError(f"找不到 5114 RGB＋特徵基底：{path}")
    return path


def _load_basis(path):
    with np.load(path, allow_pickle=False) as saved:
        bands = tuple(str(x) for x in saved["bands"])
        labels = tuple(str(x) for x in saved["labels"])
        if bands != BANDS or labels != LABELS:
            raise ValueError(
                "基底波段或成分不符合 5114 正式 RGB＋特徵模型：\n"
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


def _projection_valid(block, coverage=None):
    """Require actual coverage; F212N clipped zeros only invalidate H2."""
    observed = block if coverage is None else coverage
    valid = np.all(np.isfinite(block) & np.isfinite(observed), axis=0)
    others = [i for i in range(len(BANDS)) if i != 3]
    valid &= np.all(block[others] > 0, axis=0)
    valid &= np.all(observed[others] > 0, axis=0)
    return valid


def _f212_unusable(block, valid, coverage=None):
    """Ignore F212N if either StarNet or the original image clipped it."""
    clipped = block[3, valid] <= 0
    if coverage is not None:
        clipped |= coverage[3, valid] <= 0
    return clipped


def run(target=TARGET, input_dir="Work", pattern="cropped_starless_R_*.fits",
        output="06_NMF_fixed", sample_stride=8, chunk_rows=100, project_iters=200,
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

    full_starless = pattern == "starless_R_*.fits"
    if full_starless and not basis_from:
        raise ValueError("全域無星圖必須用 --basis-from 沿用高品質裁切區的基底；不可重新估權重。")

    paths = [Path(p) for p in sorted(glob.glob(str(source / pattern)))]
    if len(paths) != len(BANDS):
        raise ValueError(f"需要九個輸入波段，但 {source}/{pattern} 找到 {len(paths)} 個。")
    found = tuple(_normalize_band_name(x) for x in _resolve_band_names(paths, source))
    if found != BANDS:
        raise ValueError(f"輸入波段順序不符：預期 {BANDS}，實際 {found}")

    coverage_paths = [source / f"R_{i:05d}.fits" for i in range(1, len(BANDS) + 1)] if full_starless else []
    if coverage_paths and any(not path.is_file() for path in coverage_paths):
        raise FileNotFoundError("全域投影需要完整的原始 R_*.fits 作 coverage mask。")
    destination.mkdir(parents=True)
    hdus = [fits.open(path, memmap=True) for path in paths]
    coverage_hdus = []
    try:
        shape = hdus[0][0].data.shape
        if any(h[0].data.shape != shape for h in hdus):
            raise ValueError("九個輸入波段的畫布尺寸不一致。")
        coverage_hdus = [fits.open(path, memmap=True) for path in coverage_paths]
        if any(h[0].data.shape != shape for h in coverage_hdus):
            raise ValueError("原始 R_*.fits coverage mask 與全域無星圖畫布尺寸不一致。")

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
            project_iters=project_iters, rel_floor=rel_floor,
            line_leakage=np.array((H2_212_LEAK_IN_F210M, H2_470_LEAK_IN_F460M)),
            basis_source=str(basis_path) if basis_path else "trained_from_this_output",
            model_version="n159_rgb_feature_v1",
        )
        print(f"樣本 {n_sample:,} 像素；完整畫布 {shape[1]} x {shape[0]}", flush=True)
        print("第 90 百分位尺度：", dict(zip(BANDS, scales)), flush=True)

        with tempfile.TemporaryDirectory(prefix="n159_rgb_feature_") as tmp:
            planes = [
                np.memmap(Path(tmp) / f"layer_{j}.dat", dtype=np.float32,
                          mode="w+", shape=shape)
                for j in range(len(LABELS))
            ]
            n_projected = 0
            n_zero_212 = 0
            for y0 in range(0, shape[0], chunk_rows):
                y1 = min(y0 + chunk_rows, shape[0])
                block = np.stack([
                    np.asarray(h[0].data[y0:y1], dtype=np.float64) for h in hdus
                ])
                coverage = np.stack([
                    np.asarray(h[0].data[y0:y1], dtype=np.float64) for h in coverage_hdus
                ]) if coverage_hdus else None
                # Siril clipped negative F212N values to zero. Keep the other
                # eight bands at those pixels and give F212N zero fit weight.
                # On full-frame StarNet outputs, coverage comes from original R.
                valid = _projection_valid(block, coverage)
                for plane in planes:
                    plane[y0:y1] = np.nan
                if valid.any():
                    v = block[:, valid]
                    weights = _pixel_weights(v, sigma, rel_floor)
                    zero_212 = _f212_unusable(block, valid, coverage)
                    weights[3, zero_212] = 0.0
                    hcoef = _project_nnls(v, w, weights, n_iter=project_iters)
                    for j, plane in enumerate(planes):
                        layer = plane[y0:y1]
                        layer[valid] = (
                            hcoef[j] * w[OUTPUT_ANCHORS[j], j]
                        ).astype(np.float32)
                        if j == 3:
                            bad = np.zeros(valid.shape, dtype=bool)
                            bad[valid] = zero_212
                            layer[bad] = np.nan
                        plane[y0:y1] = layer
                    n_projected += int(valid.sum())
                    n_zero_212 += int(zero_212.sum())
                print(f"  投影 {y1}/{shape[0]} 列；有效像素 {n_projected:,}", flush=True)

            for plane in planes:
                plane.flush()
            for j, label in enumerate(LABELS):
                header = hdus[0][0].header.copy()
                header["FILTER"] = "MULTIBAND"
                header["NMFROLE"] = label
                header["NMFITER"] = project_iters
                header["NMFNPIX"] = n_projected
                header["NMFVER"] = "N159RGBF1"
                header.add_history("N159 RGB continuum + feature constrained unmixing")
                header.add_history("Continuum knots: F115W, F300M, F460M")
                header.add_history("Features are positive excess above the continuum model")
                header.add_history("H2 templates include F210M/F460M line leakage")
                path = destination / f"{label}.fits"
                fits.writeto(path, np.asarray(planes[j]), header, overwrite=False)
                print(f"  儲存 {path.name}", flush=True)
            save_previews(planes, destination)

        (destination / "model_report.txt").write_text(
            "N159 RGB continuum + feature constrained nonnegative unmixing\n"
            f"Input: {source} ({pattern})\n"
            f"Coverage mask: {'original R_*.fits' if full_starless else 'input sequence'}\n"
            f"Canvas: {shape[1]} x {shape[0]}\n"
            f"Pixels projected: {n_projected}\n"
            f"F212N clipped-zero pixels ignored for H2: {n_zero_212}\n"
            f"Basis: {'reused from ' + str(basis_path) if basis_path else 'fixed templates scaled from this input'}\n"
            f"Sample stride: {trained_stride}; sample pixels: {n_sample}\n"
            f"Project iterations: {project_iters}\n"
            f"Relative-error floor: {rel_floor}\n"
            "Continuum RGB knots: F115W F300M F460M, piecewise linear in wavelength.\n"
            "Feature columns: F212N, F335M, and F470N positive excess.\n"
            f"H2 2.1218 micron relative response in F210M: {H2_212_LEAK_IN_F210M:.8f}\n"
            f"H2 4.6947 micron relative response in F460M: {H2_470_LEAK_IN_F460M:.8f}\n"
            "Leakage calculated from official STScI Pandeia 5.0 throughput FITS files.\n"
            "Output planes are in input Siril intensity units.\n"
            "Feature maps are positive band excesses, not calibrated pure-species maps.\n"
            "F212N and F470N excess can retain input mosaic/background structure.\n"
            "The spectral matrix and scaling are saved in model_basis.npz.\n"
        )
        print(f"完成：{destination}")
        return destination
    finally:
        for hdu in hdus + coverage_hdus:
            hdu.close()


def main():
    ap = argparse.ArgumentParser(description="N159 RGB continuum + feature constrained unmixing")
    ap.add_argument("--target", default=TARGET)
    ap.add_argument("--input", default="Work")
    ap.add_argument("--pattern", default="cropped_starless_R_*.fits")
    ap.add_argument("--output", default="06_NMF_fixed")
    ap.add_argument("--basis-from", default=None,
                    help="全域投影必填：沿用高品質裁切區的 model_basis.npz")
    ap.add_argument("--sample-stride", type=int, default=8)
    ap.add_argument("--chunk-rows", type=int, default=100)
    ap.add_argument("--project-iters", type=int, default=200)
    ap.add_argument("--rel-floor", type=float, default=0.08)
    args = ap.parse_args()
    if min(args.sample_stride, args.chunk_rows, args.project_iters, args.rel_floor) <= 0:
        ap.error("stride、chunk rows、iterations 與 rel-floor 都必須為正值。")
    run(args.target, args.input, args.pattern, args.output,
        args.sample_stride, args.chunk_rows, args.project_iters, args.basis_from,
        args.rel_floor)


if __name__ == "__main__":
    main()
