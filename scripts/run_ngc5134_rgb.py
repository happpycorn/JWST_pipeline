"""NGC 5134: fixed nonnegative pseudo-RGB + 21 um spectral projection.

The available filters contain no optical R/V data or isolated narrow line pair.
Use F150W, F300M, and F770W as blue, green, and red display anchors. F200W
and F335M constrain the interpolation between those anchors. F2100W is kept in
an independent long-wave layer because its large background gradient should
not set the red display layer. Labels describe filters, not physical species.
"""
import argparse
import glob
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from core.nmf import _band_weights, _pixel_weights, _project_nnls
from core.pca import _resolve_band_names

BANDS = ("F150W", "F200W", "F300M", "F335M", "F770W", "F2100W")
LAM = np.array((1.501, 1.990, 2.996, 3.365, 7.7, 21.0))
ANCHORS = (0, 2, 4, 5)
LABELS = ("rgb_blue_F150W", "rgb_green_F300M", "rgb_red_F770W", "longwave_F2100W")


def build_basis(sample):
    valid = np.all(np.isfinite(sample) & (sample >= 0), axis=0)
    x = sample[:, valid]
    if x.shape[1] < 100:
        raise ValueError("六波段共同有效的抽樣像素不足")
    scales = np.percentile(x, 90, axis=1)
    if not np.all(np.isfinite(scales) & (scales > 0)):
        raise ValueError("無法估計正的波段尺度")
    _, sigma = _band_weights(x)
    w = np.zeros((len(BANDS), len(LABELS)), dtype=np.float64)
    for i, lam in enumerate(LAM):
        if lam <= LAM[ANCHORS[0]]:
            w[i, 0] = scales[ANCHORS[0]]
        elif lam < LAM[ANCHORS[1]]:
            t = (lam - LAM[ANCHORS[0]]) / (LAM[ANCHORS[1]] - LAM[ANCHORS[0]])
            w[i, 0] = (1 - t) * scales[ANCHORS[0]]
            w[i, 1] = t * scales[ANCHORS[1]]
        elif lam < LAM[ANCHORS[2]]:
            t = (lam - LAM[ANCHORS[1]]) / (LAM[ANCHORS[2]] - LAM[ANCHORS[1]])
            w[i, 1] = (1 - t) * scales[ANCHORS[1]]
            w[i, 2] = t * scales[ANCHORS[2]]
        elif lam < LAM[ANCHORS[3]]:
            # This interval contains only the F770W anchor itself.
            w[i, 2] = scales[ANCHORS[2]]
        else:
            w[i, 3] = scales[ANCHORS[3]]
    if np.linalg.matrix_rank(w) != len(LABELS):
        raise RuntimeError("RGB 基底沒有滿秩")
    return w, sigma, scales, int(valid.sum())


def _stretch(plane):
    finite = plane[np.isfinite(plane)]
    lo, hi = np.percentile(finite, (1, 99.95))
    z = np.clip((plane - lo) / max(hi - lo, 1e-30), 0, 1)
    return np.arcsinh(6 * np.nan_to_num(z)) / np.arcsinh(6)


def _previews(planes, destination):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from PIL import Image

    sampled = [np.asarray(p[::4, ::4], dtype=np.float32) for p in planes]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    for ax, label, plane in zip(axes.flat, LABELS, sampled):
        ax.imshow(_stretch(plane), cmap="gray", origin="lower", vmin=0, vmax=1)
        ax.set_title(label)
        ax.axis("off")
    fig.savefig(destination / "components.png", dpi=120)
    plt.close(fig)

    rgb = np.stack([_stretch(sampled[i]) for i in (2, 1, 0)], axis=-1)
    Image.fromarray(np.uint8(np.round(np.clip(rgb, 0, 1) * 255)), "RGB").save(
        destination / "rgb_preview.png"
    )


def run(output="06_NMF_RGB", sample_stride=8, chunk_rows=100, project_iters=200,
        rel_floor=0.08, input_pattern="starless_cropped_R_*.fits", basis_from=None):
    base = Path(config.ROOT_DIR) / "NGC 5134"
    source = base / "Work"
    destination = base / output
    if destination.exists():
        raise FileExistsError(f"輸出目錄已存在：{destination}")
    if input_pattern == "cropped_R_*.fits" and basis_from is None:
        raise ValueError("有星圖必須沿用去星圖基底，請指定 --basis-from")
    paths = [Path(p) for p in sorted(glob.glob(str(source / input_pattern)))]
    masks = [Path(p) for p in sorted(glob.glob(str(source / "cropped_R_*.fits")))]
    if len(paths) != len(BANDS) or len(masks) != len(BANDS):
        raise ValueError(f"預期各有六張輸入與原始裁切圖，實際 {len(paths)} / {len(masks)}")
    found = tuple(_resolve_band_names(paths, source))
    if found != BANDS or tuple(_resolve_band_names(masks, source)) != BANDS:
        raise ValueError(f"Siril 波段順序不符：{found}")

    hdus = [fits.open(p, memmap=True) for p in paths]
    mask_hdus = [fits.open(p, memmap=True) for p in masks]
    try:
        shape = hdus[0][0].data.shape
        if any(h[0].data.shape != shape for h in hdus + mask_hdus):
            raise ValueError("輸入畫布尺寸不一致")
        basis_path = None
        if basis_from:
            basis_path = Path(basis_from)
            if not basis_path.is_absolute():
                basis_path = base / basis_path
            if basis_path.is_dir():
                basis_path /= "model_basis.npz"
            with np.load(basis_path, allow_pickle=False) as saved:
                if tuple(saved["bands"]) != BANDS or tuple(saved["labels"]) != LABELS:
                    raise ValueError("既有基底的波段或成分與 5134 不符")
                w = np.asarray(saved["W_projection"], dtype=np.float64)
                sigma = np.asarray(saved["sigma"], dtype=np.float64)
                scales = np.asarray(saved["scales"], dtype=np.float64)
                n_sample = int(saved["sample_pixels"])
        else:
            sample = np.stack([np.asarray(h[0].data[::sample_stride, ::sample_stride],
                                          dtype=np.float64) for h in hdus])
            w, sigma, scales, n_sample = build_basis(sample)
        # Store each component in the input image scale at its anchor filter.
        # The projection coefficients themselves are dimensionless and may be
        # hundreds, which downstream FITS viewers can clip as excessive flux.
        map_scales = w[list(ANCHORS), np.arange(len(LABELS))]
        w_map = w / map_scales[None, :]
        destination.mkdir()
        np.savez(destination / "model_basis.npz", W=w_map, W_projection=w,
                 map_scales=map_scales, sigma=sigma, scales=scales,
                 bands=BANDS, labels=LABELS, wavelengths=LAM,
                 anchors=np.array(ANCHORS), sample_pixels=n_sample,
                 rel_floor=rel_floor, project_iters=project_iters)
        print(f"六波段 {shape[1]} x {shape[0]}，抽樣 {n_sample:,} 像素", flush=True)
        print(f"B/G/R/F2100 尺度: {scales[list(ANCHORS)]}", flush=True)
        print(f"基底 W:\n{w}", flush=True)

        with tempfile.TemporaryDirectory(prefix="ngc5134_rgb_") as temp:
            planes = [np.memmap(Path(temp) / f"layer_{j}.dat", dtype=np.float32,
                                mode="w+", shape=shape) for j in range(len(LABELS))]
            n_projected = 0
            for y0 in range(0, shape[0], chunk_rows):
                y1 = min(y0 + chunk_rows, shape[0])
                block = np.stack([np.asarray(h[0].data[y0:y1], dtype=np.float64)
                                  for h in hdus])
                coverage = np.stack([np.asarray(h[0].data[y0:y1], dtype=np.float64)
                                     for h in mask_hdus])
                valid = np.all(np.isfinite(coverage) & (coverage != 0), axis=0)
                valid &= np.all(np.isfinite(block) & (block >= 0), axis=0)
                for plane in planes:
                    plane[y0:y1] = np.nan
                if valid.any():
                    v = block[:, valid]
                    m = _pixel_weights(v, sigma, rel_floor)
                    hcoef = _project_nnls(v, w, m, n_iter=project_iters)
                    for j, plane in enumerate(planes):
                        segment = plane[y0:y1]
                        segment[valid] = hcoef[j].astype(np.float32)
                        plane[y0:y1] = segment
                    n_projected += int(valid.sum())
                print(f"投影 {y1}/{shape[0]} 列；有效像素 {n_projected:,}", flush=True)

            header = fits.getheader(paths[0])
            for j, label in enumerate(LABELS):
                hdr = header.copy()
                hdr["NMFCOMP"] = label
                hdr["NMFNPIX"] = n_projected
                hdr["NMFVER"] = "NGC5134RGB2"
                hdr["NMFSCAL"] = (float(map_scales[j]), "coefficient-to-input scale")
                hdr["NMFFLTR"] = (BANDS[ANCHORS[j]], "reference input filter")
                if basis_path:
                    hdr["NMFBASIS"] = (str(basis_path), "fixed basis source")
                for i, band in enumerate(BANDS):
                    hdr[f"NMFW{i:02d}"] = (float(w_map[i, j]), band)
                fits.writeto(destination / f"nmf_{label}.fits",
                             np.asarray(planes[j]) * np.float32(map_scales[j]),
                             hdr, overwrite=False)
            _previews(planes, destination)

        details = {
            "status": "complete", "completed_utc": datetime.now(timezone.utc).isoformat(),
            "model": "fixed nonnegative pseudo-RGB plus F2100W longwave projection",
            "bands": BANDS, "labels": LABELS, "wavelength_um": LAM.tolist(),
            "anchors": [BANDS[i] for i in ANCHORS], "W": w_map.tolist(),
            "W_projection": w.tolist(), "map_scales": map_scales.tolist(),
            "sigma": sigma.tolist(), "scales": scales.tolist(),
            "input_paths": [str(p) for p in paths],
            "basis_from": str(basis_path) if basis_path else None,
            "coverage_paths": [str(p) for p in masks],
            "shape": shape, "sample_pixels": n_sample, "projected_pixels": n_projected,
            "sample_stride": sample_stride, "project_iters": project_iters,
            "rel_floor": rel_floor,
            "preview_stretch": {"black_percentile": 1, "white_percentile": 99.95,
                                "arcsinh_strength": 6},
            "note": "RGB denotes JWST infrared pseudo-colour, not optical R/V. "
                    "Each FITS component uses its anchor filter's input value scale. "
                    "F2100W carries a broad background gradient and is isolated from RGB.",
        }
        (destination / "model_report.json").write_text(
            json.dumps(details, indent=2, ensure_ascii=False) + "\n"
        )
        print(f"完成：{destination}", flush=True)
        return destination
    finally:
        for h in hdus + mask_hdus:
            h.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="06_NMF_RGB")
    parser.add_argument("--input-pattern", default="starless_cropped_R_*.fits",
                        choices=("starless_cropped_R_*.fits", "cropped_R_*.fits"))
    parser.add_argument("--basis-from", help="既有去星圖基底的輸出目錄或 model_basis.npz")
    args = parser.parse_args()
    run(output=args.output, input_pattern=args.input_pattern, basis_from=args.basis_from)
