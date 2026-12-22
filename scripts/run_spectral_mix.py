"""Make a reversible RGB + emission-layer trial from Siril's N159 sequence.

The three RGB inputs retain stars.  The three signed feature *contrasts* use
StarNet's starless images.  These contrasts are useful for compositing and
diagnosis; they are not calibrated line fluxes.  Their continuum coefficients
assume locally flat F_nu, while the F335M reference is linearly interpolated
in wavelength.  Save signed FITS before applying any display stretch.

Usage:
    jwst_env/bin/python scripts/run_spectral_mix.py
    jwst_env/bin/python scripts/run_spectral_mix.py --roi 5000,5000,1200,1200 \
        --output /tmp/jwst_spectral_mix_pilot
"""

import argparse
import json
import warnings
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from astropy.io import fits
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from core.pca import _load_conversion_map


TARGET = "Proposal 5114"
BANDS = {
    1: "F115W", 2: "F140M", 3: "F210M", 4: "F212N",
    5: "F300M", 6: "F335M", 7: "F360M", 8: "F444W;F470N", 9: "F460M",
}
LAYER_NAMES = (
    "rgb_blue_F140M", "rgb_green_F300M", "rgb_red_F460M",
    "H2_212_contrast", "H2_470_contrast", "PAH_335_contrast",
)
PAH_T = (3.365 - 2.996) / (3.621 - 2.996)
FEATURE_GAIN = {"H2_212_contrast": 0.45, "H2_470_contrast": 0.35,
                "PAH_335_contrast": 0.40}
COLOR_MIX = {
    "red": {"rgb_red_F460M": 1.0, "H2_470_contrast": 1.0,
            "PAH_335_contrast": 0.65},
    "green": {"rgb_green_F300M": 1.0, "H2_212_contrast": 0.65,
              "PAH_335_contrast": 0.80},
    "blue": {"rgb_blue_F140M": 1.0, "H2_212_contrast": 1.0},
}


def _parse_roi(value, shape):
    if value is None:
        return (0, 0, shape[1], shape[0])
    try:
        x, y, w, h = (int(part) for part in value.split(","))
    except (TypeError, ValueError) as exc:
        raise ValueError("--roi 格式必須是 x,y,width,height") from exc
    if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > shape[1] or y + h > shape[0]:
        raise ValueError(f"--roi 超出畫布 {shape[1]}×{shape[0]}")
    return (x, y, w, h)


def _header(source, width, height, x0, y0, name):
    hdr = source.copy()
    for key in ("BSCALE", "BZERO", "CHECKSUM", "DATASUM", "DATAMIN", "DATAMAX"):
        hdr.remove(key, ignore_missing=True, remove_all=True)
    hdr["SIMPLE"] = True
    hdr["BITPIX"] = -32
    hdr["NAXIS"] = 2
    hdr["NAXIS1"] = width
    hdr["NAXIS2"] = height
    if "CRPIX1" in hdr:
        hdr["CRPIX1"] -= x0
    if "CRPIX2" in hdr:
        hdr["CRPIX2"] -= y0
    hdr["MIXLAYER"] = (name, "spectral-mix trial layer")
    hdr["BUNIT"] = ("Siril-scaled flux density", "same common scale as R_*.fits")
    if "contrast" in name:
        hdr["MIXNOTE"] = ("signed contrast; not line flux", "do not clip for analysis")
    return hdr


def _layer_block(original, starless, valid):
    # Flat F_nu predicts a continuum ratio of one in calibrated flux-density
    # images.  The R_*.fits sequence has a shared Siril scale, so ratios remain.
    layers = (
        original[2], original[5], original[9],
        starless[4] - starless[3],
        starless[8] - starless[9],
        starless[6] - ((1 - PAH_T) * starless[5] + PAH_T * starless[7]),
    )
    return {name: np.where(valid, data, np.nan).astype(np.float32)
            for name, data in zip(LAYER_NAMES, layers)}


def _area_sample(data, stride):
    """Average preview pixels so high-frequency detector noise does not alias."""
    height, width = data.shape
    padded = np.pad(data, ((0, -height % stride), (0, -width % stride)),
                    mode="constant", constant_values=np.nan)
    tiles = padded.reshape(padded.shape[0] // stride, stride,
                           padded.shape[1] // stride, stride)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(tiles, axis=(1, 3)).astype(np.float32)


def _limits(sample, feature):
    values = sample[np.isfinite(sample)]
    if not len(values):
        raise ValueError("共同有效區域是空的，無法產生權重。")
    # A visual black point is separate from the signed scientific contrast.
    lo_pct = 50 if feature else 5
    black, white = np.percentile(values, [lo_pct, 99.7])
    if white <= black:
        raise ValueError("顯示用分位數沒有正範圍，請檢查輸入資料。")
    return {"black": float(black), "white": float(white),
            "linear_weight": float(1 / (white - black)),
            "black_percentile": lo_pct, "white_percentile": 99.7,
            "signed_p01": float(np.percentile(values, 1)),
            "signed_p50": float(np.percentile(values, 50)),
            "signed_p99": float(np.percentile(values, 99))}


def _normalized(data, name, limits):
    info = limits[name]
    result = np.asarray(data, dtype=np.float32) - info["black"]
    np.maximum(result, 0, out=result)
    result *= info["linear_weight"]
    if name in FEATURE_GAIN:
        result *= FEATURE_GAIN[name]
    return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)


def _color_plane(layers, color, limits):
    linear = None
    for name, mix in COLOR_MIX[color].items():
        term = _normalized(layers[name], name, limits) * mix
        linear = term if linear is None else linear + term
    # One common asinh curve for the three channels preserves their balance.
    plane = np.arcsinh(8.0 * linear) / np.arcsinh(8.0)
    return np.clip(plane, 0, 1).astype(np.float32)


def _write_preview(samples, limits, output):
    rgb = np.stack([_color_plane(samples, c, limits) for c in ("red", "green", "blue")], axis=-1)
    Image.fromarray(np.uint8(np.round(rgb * 255)), "RGB").save(output / "rgb_preview.png")

    # A six-panel diagnostic is useful when a color looks attractive but a
    # line contrast is actually dominated by a broad gradient or noise.
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 10), constrained_layout=True)
    for ax, name in zip(axes.flat, LAYER_NAMES):
        img = _normalized(samples[name], name, limits)
        ax.imshow(np.arcsinh(8 * img) / np.arcsinh(8), origin="lower", cmap="gray", vmin=0, vmax=1)
        ax.set_title(name)
        ax.axis("off")
    fig.savefig(output / "layers_preview.png", dpi=120)
    plt.close(fig)


def run(work_dir: Path, output: Path, roi=None, rows=128, preview_stride=8):
    mapping, conversion = _load_conversion_map(work_dir)
    if any(mapping.get(i) != band for i, band in BANDS.items()):
        raise ValueError(f"Siril 對應表不符合預期：{conversion}, {mapping}")

    output.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        original = {i: stack.enter_context(fits.open(work_dir / f"R_{i:05d}.fits", memmap=True))[0].data
                    for i in BANDS}
        starless = {i: stack.enter_context(fits.open(work_dir / f"starless_R_{i:05d}.fits", memmap=True))[0].data
                    for i in (3, 4, 5, 6, 7, 8, 9)}
        shapes = {a.shape for a in (*original.values(), *starless.values())}
        if len(shapes) != 1:
            raise ValueError(f"輸入尺寸不一致：{shapes}")
        shape = shapes.pop()
        x0, y0, width, height = _parse_roi(roi, shape)
        source_header = fits.getheader(work_dir / "R_00002.fits")

        writers = {name: fits.StreamingHDU(
            str(output / f"{name}.fits"), _header(source_header, width, height, x0, y0, name))
            for name in LAYER_NAMES}
        samples = {name: [] for name in LAYER_NAMES}
        valid_count = 0
        try:
            for oy in range(0, height, rows):
                ey = min(oy + rows, height)
                sl = np.s_[y0 + oy:y0 + ey, x0:x0 + width]
                org = {i: a[sl] for i, a in original.items()}
                star = {i: a[sl] for i, a in starless.items()}
                valid = np.ones((ey - oy, width), dtype=bool)
                for arr in org.values():
                    valid &= np.isfinite(arr) & (arr != 0)
                for arr in star.values():
                    valid &= np.isfinite(arr)
                valid_count += int(valid.sum())
                layers = _layer_block(org, star, valid)
                for name, arr in layers.items():
                    writers[name].write(arr)
                    samples[name].append(_area_sample(arr, preview_stride))
                if (ey == height) or (ey // rows) % 10 == 0:
                    print(f"  signed layers: {ey}/{height} rows, valid={valid_count:,}", flush=True)
        finally:
            for writer in writers.values():
                writer.close()

    sampled = {name: np.concatenate(blocks, axis=0) for name, blocks in samples.items()}
    limits = {name: _limits(sampled[name], "contrast" in name) for name in LAYER_NAMES}
    _write_preview(sampled, limits, output)

    # FITS convention: first plane is red, then green, then blue.  This is a
    # display product, while the six layer files retain their signed values.
    cube_header = _header(source_header, width, height, x0, y0, "rgb_composite")
    cube_header["NAXIS"] = 3
    cube_header["NAXIS3"] = 3
    cube_header["BUNIT"] = "display [0,1]"
    cube_header["MIXNOTE"] = "asinh display RGB; see weights.json"
    cube = fits.StreamingHDU(str(output / "rgb_composite.fits"), cube_header)
    try:
        with ExitStack() as stack:
            maps = {name: stack.enter_context(fits.open(output / f"{name}.fits", memmap=True))[0].data
                    for name in LAYER_NAMES}
            for color in ("red", "green", "blue"):
                for y in range(0, height, rows):
                    ey = min(y + rows, height)
                    block = {name: a[y:ey] for name, a in maps.items() if name in COLOR_MIX[color]}
                    cube.write(_color_plane(block, color, limits))
                print(f"  composite FITS: {color} plane complete", flush=True)
    finally:
        cube.close()

    metadata = {
        "target": TARGET, "input": str(work_dir), "conversion_table": str(conversion),
        "roi_xywh": [x0, y0, width, height], "valid_pixels": valid_count,
        "valid_fraction": valid_count / (width * height),
        "physical_status": "signed feature contrasts, not calibrated line or PAH flux",
        "feature_equations": {
            "H2_212_contrast": "starless_F212N - starless_F210M",
            "H2_470_contrast": "starless_F470N - starless_F460M",
            "PAH_335_contrast": f"starless_F335M - {1-PAH_T:.6f}*starless_F300M - {PAH_T:.6f}*starless_F360M",
        },
        "continuum_assumption": "flat F_nu for nearby narrow/medium pairs; PAH continuum linear in pivot wavelength",
        "rgb_source_bands": {"blue": "F140M", "green": "F300M", "red": "F460M"},
        "limits_and_display_weights": limits,
        "feature_display_gain": FEATURE_GAIN,
        "channel_mix": COLOR_MIX,
        "display_transfer": "clip(asinh(8*nonnegative_linear_mix)/asinh(8), 0, 1)",
        "cautions": [
            "F210M and F460M passbands include their nearby narrow lines; contrasts attenuate line flux.",
            "F360M can contain PAH emission; F335M contrast is a diagnostic proxy.",
            "StarNet starless pixels are model outputs; validate line morphology against original images.",
            "Display black points and clipping apply only to preview and rgb_composite.fits; signed layer FITS are unchanged.",
        ],
    }
    (output / "weights.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(f"Done: {output}")


def main():
    ap = argparse.ArgumentParser(description="N159 spectral RGB/feature-layer trial")
    ap.add_argument("--target", default=TARGET)
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--output", default=None)
    ap.add_argument("--roi", default=None, help="optional pilot region x,y,width,height")
    ap.add_argument("--rows", type=int, default=128)
    ap.add_argument("--preview-stride", type=int, default=8)
    args = ap.parse_args()
    if args.rows <= 0 or args.preview_stride <= 0:
        ap.error("--rows 和 --preview-stride 必須是正整數")
    base = config.ROOT_DIR / args.target
    work_dir = Path(args.work_dir) if args.work_dir else base / "Work"
    output = Path(args.output) if args.output else base / "07_SpectralMix_trial1"
    run(work_dir, output, args.roi, args.rows, args.preview_stride)


if __name__ == "__main__":
    main()
