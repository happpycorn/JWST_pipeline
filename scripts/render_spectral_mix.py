"""Re-render an existing spectral-mix trial without changing its signed layers."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from astropy.io import fits
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_spectral_mix import (
    FEATURE_GAIN, LAYER_NAMES, _area_sample, _color_plane,
)


def render(output: Path, label: str, h2_212: float, h2_470: float,
           pah: float, rows: int = 128, preview_stride: int = 8, full: bool = False):
    if any(x < 0 for x in (h2_212, h2_470, pah)):
        raise ValueError("顯示增益不能是負數")
    info = json.loads((output / "weights.json").read_text())
    limits = info["limits_and_display_weights"]
    FEATURE_GAIN.update({"H2_212_contrast": h2_212,
                         "H2_470_contrast": h2_470,
                         "PAH_335_contrast": pah})
    height, width = info["roi_xywh"][3], info["roi_xywh"][2]
    with ExitStack() as stack:
        maps = {name: stack.enter_context(fits.open(output / f"{name}.fits", memmap=True))[0].data
                for name in LAYER_NAMES}
        samples = {name: [] for name in LAYER_NAMES}
        for y in range(0, height, rows):
            ey = min(y + rows, height)
            for name, data in maps.items():
                samples[name].append(_area_sample(data[y:ey], preview_stride))
        samples = {name: np.concatenate(blocks, axis=0) for name, blocks in samples.items()}
        rgb = np.stack([_color_plane(samples, c, limits)
                        for c in ("red", "green", "blue")], axis=-1)
        Image.fromarray(np.uint8(np.round(rgb * 255)), "RGB").save(
            output / f"rgb_preview_{label}.png")

        if full:
            header = fits.getheader(output / "rgb_blue_F140M.fits")
            header["NAXIS"] = 3
            header["NAXIS3"] = 3
            header["BUNIT"] = "display [0,1]"
            header["MIXLAYER"] = "rgb_composite"
            header["MIXNOTE"] = "asinh display RGB; see weights metadata"
            cube = fits.StreamingHDU(str(output / f"rgb_composite_{label}.fits"), header)
            try:
                for color in ("red", "green", "blue"):
                    for y in range(0, height, rows):
                        ey = min(y + rows, height)
                        block = {name: a[y:ey] for name, a in maps.items()}
                        cube.write(_color_plane(block, color, limits))
                    print(f"{color} plane complete", flush=True)
            finally:
                cube.close()

    details = {"source_layers": str(output), "label": label,
               "feature_display_gain": dict(FEATURE_GAIN),
               "purpose": "display balance; signed contrast FITS and their equations unchanged",
               "note": "H2 gains are reduced because full-frame contrast maps contain rectangular background residuals"}
    (output / f"render_{label}.json").write_text(json.dumps(details, indent=2) + "\n")
    print(f"Rendered {label}: {output}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--label", default="conservative")
    ap.add_argument("--h2-212", type=float, default=0.04)
    ap.add_argument("--h2-470", type=float, default=0.04)
    ap.add_argument("--pah", type=float, default=0.30)
    ap.add_argument("--full", action="store_true", help="also write full-resolution 3-plane RGB FITS")
    args = ap.parse_args()
    render(args.output, args.label, args.h2_212, args.h2_470, args.pah,
           full=args.full)


if __name__ == "__main__":
    main()
