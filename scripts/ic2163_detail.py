"""Render native-scale optical / MIRI detail with the v1 five-component colors."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image, ImageDraw, ImageFont

from scripts.ic2163_views import color, color_fields, render

GAINS = [
    ("F555W", 1.45),
    ("F814W", 1.25),
    ("F770W", 0.148),
    ("F1500W", 0.092),
]


def detail_map(v1, d, cache):
    grid = json.loads((v1 / "grid.json").read_text())
    ref = WCS(fits.getheader(d / "F555W.fits", "SCI"))
    size = (2220, 5040)
    total = np.zeros(size, "f4")
    for band, gain in GAINS:
        rec = grid[band]
        src = np.load(d / (band + "_detail.npy"), mmap_mode="r")
        sx, sy = rec["shift_px"]
        mir = band in ["F770W", "F1500W"]
        if mir:
            path = Path(rec["file"])
            ext = 0 if rec["background"].get("source") == "MIRI_flat_v4" else "SCI"
            w = WCS(fits.getheader(path if cache is None else cache / path.name, ext))
            # I2D and HST mosaics are rectified. Test the affine approximation
            # against the WCS on a grid, including all four corners.
            y, x = np.mgrid[0:2220:90, 0:5040:120]
            x = np.append(x, [5039, 0, 5039])
            y = np.append(y, [0, 2219, 2219])
            u, v = w.world_to_pixel_values(*ref.pixel_to_world_values(x + sx, y + sy))
            design = np.stack([x, y, np.ones_like(x)], 1)
            source = np.stack([u, v], 1)
            matrix = np.linalg.lstsq(design, source, rcond=None)[0].T
            error = np.linalg.norm(design @ matrix.T - source, axis=1).max()
            print(band, "max affine residual (px)", error, flush=True)
            assert error < 0.02
        else:
            matrix = np.array([[1.0, 0.0, sx], [0.0, 1.0, sy]])
        sample = cv2.warpAffine(
            src, matrix, size[::-1], flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
        )
        total += gain * sample
    return total


def compare(v1, d, rgb):
    font = ImageFont.truetype("/mnt/c/Windows/Fonts/msjhbd.ttc", 18)
    out = Image.new("RGB", (1320, 829), "#0c1018")
    draw = ImageDraw.Draw(out)
    for i, t in enumerate(["原始分解", "只補內部缺口", "補洞＋原始亮度細節"]):
        draw.text((12 + 435 * i, 10), t, "#cce3ff", font)
    for col, img in enumerate(
        [Image.open(v1 / "palette.png"), Image.open(d / "palette_repaired.png"), rgb]
    ):
        scale = 3 if col < 2 else 1
        for row, (x, y) in enumerate([(1257, 357), (1606, 240), (935, 435)]):
            l = (x - 70) * 3 // scale
            t = (y - 42) * 3 // scale
            a = img.crop((l, t, l + 420 // scale, t + 252 // scale))
            out.paste(
                a.resize((420, 252), Image.Resampling.BILINEAR),
                (12 + 435 * col, 46 + 260 * row),
            )
    out.save(d / "comparison.png")


def run(v1, d, cache=None):
    cv2.setNumThreads(2)
    with fits.open(d / "split5_display.fits") as h:
        c = np.stack(
            [h[b].data for b in ("BLUE", "MID", "RED", "MIR_LOW", "MIR_HIGH")], 2
        )
        obs = h["FOOTPRINT"].data.astype("u1")
        repair = h["REPAIRED"].data.astype("u1")
    color(c).save(d / "palette_repaired.png")
    detail = detail_map(v1, d, cache)
    flux, chroma = color_fields(c)
    valid = obs + repair
    support = cv2.resize(valid.astype("f4"), (5040, 2220))
    support = np.maximum(support, 0.0001)

    def up(z):
        return cv2.resize(np.nan_to_num(z), (5040, 2220)) / support

    broad = up(flux)
    # Estimate the local conversion from this four-band luminance to the
    # five-component flux at the analysis PSF. Avoid subtracting star profiles.
    with fits.open(d / "analysis_display.fits") as h:
        proxy = sum(h[b].data * k for b, k in GAINS)

    def smooth(z):
        return cv2.GaussianBlur(np.where(valid > 0, z, 0).astype("f4"), (0, 0), 2.0)

    gain = (smooth(flux) + 0.08) / (np.maximum(smooth(proxy), 0) + 0.08)
    high = detail * up(np.where(valid, gain, np.nan))
    weight = broad / (broad + 0.105)
    light = weight * high + (1 - weight) * broad
    rgb = np.empty((*light.shape, 3), "f4")
    for i in range(3):
        rgb[:, :, i] = up(chroma[:, :, i])
    for j in range(0, len(light), 128):
        sl = slice(j, j + 128)
        rgb[sl] = render(light[sl], rgb[sl])

    def repeat(m):
        return np.repeat(np.repeat(m, 3, 0), 3, 1)

    mask = repeat(valid) == 0
    rgb[mask] = np.nan
    assert np.isfinite(rgb[~mask]).all()
    packed = np.uint16(np.clip(np.nan_to_num(rgb) * 65535 + 0.5, 0, 65535))
    assert cv2.imwrite(
        str(d / "palette_5040.tif"),
        packed[:, :, ::-1],
        [cv2.IMWRITE_TIFF_COMPRESSION, 1],
    )
    img = Image.fromarray(np.uint8(packed >> 8))
    img.save(d / "palette_5040.png", compress_level=2)
    compare(v1, d, img)
    hdr = WCS(fits.getheader(d / "F555W.fits", "SCI")).to_header()
    hdr["BUNIT"] = "1"
    hdr["COLFWHM"] = 0.645
    hd = fits.HDUList(
        [fits.PrimaryHDU(), fits.ImageHDU(np.moveaxis(rgb, 2, 0), hdr, name="SCI")]
    )
    for name, a in [("FOOTPRINT", obs), ("REPAIRED", repair)]:
        mask_hdu = fits.ImageHDU(repeat(a), hdr, name=name)
        mask_hdu.header["MASKTYPE"] = "V1_GRID" if name == "FOOTPRINT" else "INTERP"
        hd.append(mask_hdu)
    hd.writeto(d / "rgb_display.fits", checksum=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
