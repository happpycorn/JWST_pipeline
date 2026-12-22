"""Run one operation on registered FITS layers, preserving their common support."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from .color import recolor, screen
from .stars import render_model


def parser():
    ap = argparse.ArgumentParser(prog="python -m Toolkit", description=__doc__)
    commands = ap.add_subparsers(dest="operation", required=True)
    for name, description, inputs in [
        ("star-model", "Render a measured PSF and x,y,flux CSV on a band grid", ["band"]),
        ("subtract-stars", "Subtract a same-grid model and retain signed residuals", ["band", "model"]),
        ("restore", "Regularized 53A or 53B restoration on one linear starless band", ["image"]),
        ("rgb", "Stack three single bands as RGB without stretching", ["red", "green", "blue"]),
        ("recolor", "Combine display luminance with RGB chromaticity in [0,1]", ["luminance", "color"]),
        ("screen", "Blend two display RGB layers in [0,1]", ["nebula", "stars"]),
    ]:
        cmd = commands.add_parser(name, help=description, description=description)
        for key in inputs:
            cmd.add_argument(key, type=Path)
        if name == "star-model":
            cmd.add_argument("--psf", type=Path, required=True, help="Odd centered PSF in band pixels")
            cmd.add_argument("--catalog", type=Path, required=True, help="CSV with zero-based x,y,flux")
        if name == "restore":
            cmd.add_argument("--psf", type=Path, required=True, help="2D PSF or BANDn cube")
            cmd.add_argument("--band", help="Filter label for a PSF cube")
            cmd.add_argument("--mode", choices=("A", "B"), required=True,
                             help="A for independent gain, B for the common target")
            cmd.add_argument("--noise", type=float, help="Faint-tile scatter, paired with --mid")
            cmd.add_argument("--mid", type=float, help="Typical positive intensity, paired with --noise")
        cmd.set_defaults(inputs=inputs)
        cmd.add_argument("-o", "--output", required=True, type=Path, help="Fresh output FITS")
    return ap


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    op = args.operation
    display = op in ("screen", "recolor")
    with ExitStack() as stack:
        layers, masks, grids, headers = [], [], [], []
        for name in args.inputs:
            path = getattr(args, name)
            hdus = stack.enter_context(fits.open(path, memmap=True))
            hdu = hdus["SCI"] if "SCI" in hdus else hdus[0]
            data = hdu.data
            if data is None or data.dtype.kind != "f":
                raise ValueError(f"{path} must contain floating-point FITS data")
            rgb = name in ("nebula", "stars", "color")
            if data.ndim != (3 if rgb else 2) or (rgb and data.shape[0] != 3):
                raise ValueError(f"Unexpected layer shape for {name}: {data.shape}")
            grid = WCS(hdu.header, naxis=2)
            if grid.has_distortion:
                raise ValueError("Reproject distorted inputs onto a common FITS grid first")
            if layers and (data.shape[-2:] != shape
                           or not grid.wcs.compare(grids[0].wcs, tolerance=1e-10)
                           or hdu.header.get("ROWORDER") != headers[0].get("ROWORDER")):
                raise ValueError("Use a common undistorted grid and matching ROWORDER")
            shape = data.shape[-2:]
            layers.append(data)
            grids.append(grid)
            headers.append(hdu.header)
            if "FOOTPRINT" in hdus:
                mask = hdus["FOOTPRINT"].data
                if mask.shape != shape:
                    raise ValueError(f"Wrong FOOTPRINT dimensions in {path}")
                masks.append(mask)
        if op == "subtract-stars":
            for key in ("BUNIT", "FILTER", "PUPIL"):
                first, other = (header.get(key) for header in headers)
                if first != other and (key == "BUNIT" or (first and other)):
                    raise ValueError(f"Match the band and model {key} before subtraction")

        # Disk-backed output keeps working memory bounded on large mosaics.
        scratch = Path(stack.enter_context(TemporaryDirectory(dir=args.output.parent)))
        out_shape = shape if op in ("star-model", "subtract-stars", "restore") else (3, *shape)
        result = np.memmap(scratch / "pixels", dtype=">f4", mode="w+", shape=out_shape)
        valid = np.memmap(scratch / "valid", dtype="uint8", mode="w+", shape=shape)
        if op == "star-model":
            render_model(result, args.psf, args.catalog)

        for start in range(0, shape[0], 256):
            rows = slice(start, start + 256)
            blocks = [a[..., rows, :].astype(np.float32) for a in layers]
            good = np.ones(blocks[0].shape[-2:], dtype=bool)
            for mask in masks:
                good &= mask[rows] > 0
            for block in blocks:
                finite = np.isfinite(block)
                good &= finite.all(axis=0) if block.ndim == 3 else finite
            for block in blocks:
                block[..., ~good] = 0
                if display and (block.min() < 0 or block.max() > 1):
                    raise ValueError("Use stretched display layers in [0,1]")
            tile = result[..., rows, :]
            if op == "subtract-stars":
                tile[:] = blocks[0] - blocks[1]
            elif op == "restore":
                tile[:] = blocks[0]
            elif op == "rgb":
                tile[:] = np.stack(blocks)
            elif op == "recolor":
                tile[:] = recolor(*blocks)
            elif op == "screen":
                tile[:] = screen(*blocks)
            if not np.isfinite(tile).all():
                raise ValueError("Non-finite result on valid support")
            tile[..., ~good] = np.nan
            valid[rows] = good
        if not valid.any():
            raise ValueError("No common valid pixels")

        header = grids[0].to_header(relax=True)
        for key in ("ROWORDER", "OBJECT", "TELESCOP"):
            if key in headers[0]:
                header[key] = headers[0][key]
        if result.ndim == 2:
            for key in ("BUNIT", "FILTER", "PUPIL", "INSTRUME"):
                if key in headers[0]:
                    header[key] = headers[0][key]
        else:
            header["CHANNELS"] = "RGB"
        if op == "restore":
            from .restoration import restore

            header.update(restore(result, args, headers[0], grids[0]))
            header.add_history("Regularized display restoration before spectral fitting.")
        header["LAYER"] = op
        for key, value in vars(args).items():
            if isinstance(value, Path) and key != "output":
                header.add_history(f"{key} = {value.name}".encode("ascii", "backslashreplace").decode())
        footprint = fits.ImageHDU(valid, name="FOOTPRINT")
        footprint.header["MASKTYPE"] = ("VALID", "Finite intersection including supplied masks")
        product = fits.HDUList([fits.PrimaryHDU(result, header), footprint])
        product.writeto(args.output, checksum=True, overwrite=False)


def main():
    ap = parser()
    try:
        run(ap.parse_args())
    except (OSError, ValueError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
