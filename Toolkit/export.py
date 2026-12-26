"""Write finished pictures. Arrays are RGB with the top row first."""

from pathlib import Path

import cv2 as cv
import numpy as np
import tifffile
from PIL import Image, ImageCms

ICC = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def tiff16(path, rgb, description=None):
    """A 16-bit sRGB TIFF, read back and compared."""
    tifffile.imwrite(
        path, rgb, photometric="rgb", metadata=None, iccprofile=ICC, description=description
    )
    if not np.array_equal(tifffile.memmap(path, mode="r"), rgb):
        raise ValueError(f"{path} did not round-trip")


def jpeg(path, rgb8, quality=100):
    Image.fromarray(rgb8).save(path, quality=quality, subsampling=0, icc_profile=ICC)


def dithered(path, rgb, quality=96):
    """An 8-bit JPEG from [0,1] floats. The noise hides bands in smooth sky."""
    bgr = np.ascontiguousarray(rgb[..., ::-1])
    noise = np.random.default_rng(1).random(bgr.shape, "f4")
    out = np.uint8(np.clip(bgr * 255 + noise, 0, 255))
    cv.imwrite(str(path), out, [cv.IMWRITE_JPEG_QUALITY, quality])


def pair(folder, name, rgb):
    """The usual two files for a [0,1] picture: 16-bit TIFF and dithered JPEG."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tiff16(folder / f"{name}.tif", np.uint16(rgb * 65535 + 0.5))
    dithered(folder / f"{name}.jpg", rgb)
