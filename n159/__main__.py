"""Render the approved N159 55 composite from three saved inputs."""

import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image, ImageCms

from .stars import FULL, HEIGHT, WIDTH, catalog, check_rect, composite, profile, render

MEASUREMENTS = "35_N159_V5_1/source/measurements.npz"
REFERENCE = "47_N159_SimpleStars/Stars47_SimpleV2_stretched.fits"
SKY = "53D_N159_AColorC/SL53D_stretched.fits"


@contextmanager
def layer(path, name):
    """A FITS primary HDU stored bottom-up. Consumers see top-down rows."""
    with fits.open(path, memmap=True) as hd:
        h = hd[0].header
        if (
            h.get("LAYER") != name
            or h.get("STRETCH") != "APPLIED"
            or h.get("ROWORDER") != "BOTTOM-UP"
            or hd[0].shape != (3, HEIGHT, WIDTH)
        ):
            raise ValueError(f"Wrong layer, stretch, row order or dimensions in {path}")
        yield hd[0].data[:, ::-1], WCS(h, naxis=2).wcs


def build(root, rect, threads):
    check_rect(rect)
    x, y, w, h = rect
    with np.load(root / MEASUREMENTS, allow_pickle=False) as values:
        points = catalog(values)
    if len(points) != 308213:
        raise ValueError("Expected the N159 V5.1 catalog, including off-frame sources")
    with layer(root / REFERENCE, "Stars47_SimpleV2_stretched") as (ref, wcs):
        tex, env = profile(ref[:, 2898 - 170 : 2898 + 170, 6248 - 170 : 6248 + 170])
    with layer(root / SKY, "SL53D_stretched") as (sky, grid):
        if not grid.compare(wcs):
            raise ValueError("Reference and starless WCS differ")
        lc = render(points, tex, env, rect, threads)
        result = np.empty((h, w, 3), "uint16")
        for start in range(0, h, 128):
            end = min(h, start + 128)
            result[start:end] = composite(
                sky[:, y + start : y + end, x : x + w], lc[start:end]
            )
    return result


def export(result, dest, rect):
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    name = "N159_55_54F" if rect == FULL else "N159_55_54F_crop"
    tif = dest / (name + ".tif")
    tifffile.imwrite(
        tif,
        result,
        photometric="rgb",
        metadata=None,
        iccprofile=icc,
        description="JWST Proposal 5114 / N159 / 53D nebula with global 54F synthetic stars",
    )
    if not np.array_equal(tifffile.memmap(tif, mode="r"), result):
        raise ValueError("TIFF did not round-trip")
    for variant, pixels in [("", result), ("_rot180", result[::-1, ::-1])]:
        im = Image.fromarray(np.uint8(pixels >> 8))
        im.save(
            dest / (name + variant + "_Q100.jpg"),
            quality=100,
            subsampling=0,
            icc_profile=icc,
        )
    (dest / "render.json").write_text(
        json.dumps(
            {
                "crop_xywh": rect,
                "origin": "top-left, zero-based",
                "inputs": [MEASUREMENTS, REFERENCE, SKY],
                "stars": "54F",
                "nebula": "53D",
                "output": name + ".tif",
            },
            indent=2,
        )
        + "\n"
    )


def main():
    ap = argparse.ArgumentParser(prog="python -m n159", description=__doc__)
    ap.add_argument("root", type=Path, help="Proposal 5114 directory")
    ap.add_argument("output", type=Path, help="New output directory")
    ap.add_argument(
        "--crop",
        nargs=4,
        metavar=("X", "Y", "WIDTH", "HEIGHT"),
        type=int,
        default=FULL,
        help="Zero-based top-left coordinates before rotation",
    )
    ap.add_argument("--threads", type=int, default=min(os.cpu_count() or 1, 12))
    ap.add_argument(
        "--verify",
        type=Path,
        help="Compare against a full-size uncompressed RGB16 TIFF, including when cropping",
    )
    args = ap.parse_args()
    rect = tuple(args.crop)
    if args.output.exists() or args.output.is_symlink():
        ap.error("Choose a new output directory")
    try:
        result = build(args.root, rect, args.threads)
        if args.verify:
            original = tifffile.memmap(args.verify, mode="r")
            x, y, w, h = rect
            if (
                original.dtype != np.uint16
                or original.shape != (HEIGHT, WIDTH, 3)
                or not np.array_equal(original[y : y + h, x : x + w], result)
            ):
                raise ValueError("RGB16 pixel comparison failed")
            print(f"Identical to reference across {w * h:,} pixels.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent, prefix=".n159-") as t:
            export(result, Path(t), rect)
            Path(t).rename(args.output)
        print(f"Saved {args.output}")
    except (OSError, ValueError, KeyError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
