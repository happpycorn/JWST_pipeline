"""Export the cropped N159 pre-stretch RGB layers and the native detail inputs."""

import argparse
import tempfile
from pathlib import Path

import cv2 as cv
import n159_detail as nd
import n159_palettes as base
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

W, H = base.CW, base.CH
REF = "19_N159_stars/Stars_RGB.fits"
SKY = "N159_Nebula_RGB"
STARS = "N159_Stars_V4_RGB"
BOTH = "N159_Combined_RGB"


def geometry(root):
    original = WCS(fits.getheader(root / REF), naxis=2)
    m = base.transform(1).copy()
    # Q uses top-down raster coordinates. FITS stores the bottom row first.
    m[1] *= -1
    m[1, 2] += H - 1
    lin = m[:, :2]
    h = original.to_header()
    cd = original.pixel_scale_matrix @ np.linalg.inv(lin)
    ctr = lin @ (original.wcs.crpix - 1) + m[:, 2] + 1
    for i in range(2):
        h.remove(f"CDELT{i + 1}")
        h[f"CRPIX{i + 1}"] = float(ctr[i])
        for j in range(2):
            h.remove(f"PC{i + 1}_{j + 1}", ignore_missing=True)
            h[f"CD{i + 1}_{j + 1}"] = float(cd[i, j])
    h["OBJECT"] = "N159"
    h["PROPOSID"] = "5114"
    h["BUNIT"] = "relative"
    h["ROWORDER"] = "BOTTOM-UP"
    h["STRETCH"] = "NONE"
    h["HISTORY"] = "Q framing. Unstretched working data. Not for photometry."
    return h


def export(folder, name, hdr, values, history, band=None):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (name + ".fits")
    if path.exists():
        raise FileExistsError(path)
    h = hdr.copy()
    h["LAYER"] = name
    if band:
        h["FILTER"] = band
    else:
        h["COLORSPC"] = "RGB"
        h["HISTORY"] = "Planar RGB. Relative strengths; no display profile or gamma."
    for note in history:
        h["HISTORY"] = note
    assert values.shape == ((H, W) if band else (3, H, W))
    assert values.dtype == np.dtype(">f4") and values.flags.c_contiguous
    assert np.isfinite(values).all()
    print("Writing", name, values.min(), values.max(), flush=True)
    tmp = path.with_suffix(".part")
    fits.writeto(tmp, values, h, checksum=True, overwrite=True)
    assert tmp.stat().st_size % 2880 == 0
    tmp.replace(path)
    print("Saved", name, flush=True)


def prestretch(fields):
    # n159_coherence.sky up to, but excluding, the first stretch().
    b, m, r, p = fields.transpose(2, 0, 1)
    u = (0.77334154 * m + 0.22665846 * r + p - 4) / 54 + 0.003
    green = (
        0.47 * ((m - 2.1) / 16 - 0.019) + 0.095 * u + 0.435 * ((r - 6.5) / 39 + 0.027)
    )
    blue = 0.73 * ((m - 2.1) / 16 - 0.019) + 0.37 * ((b - 4.6) / 12 - 0.008)
    return np.stack([1.09 * u, green, blue], axis=2)


def main_layers(root, t, out):
    hdr = geometry(root)
    star = base.sf.load(t, "Stars_RGB")
    a = np.empty((3, H, W), dtype=">f4")
    for i in range(3):
        native = star[i].astype("f")
        plane = cv.warpAffine(
            native, base.transform(1), (W, H), flags=cv.INTER_LINEAR, borderValue=np.nan
        )
        a[i] = plane[::-1]
        del native, plane
    del star
    export(
        out,
        STARS,
        hdr,
        a,
        [
            "V4 colour stars, reshaped spikes, no highlight desaturation.",
            "From 19_N159_stars/Stars_RGB.fits. Bilinear resampling.",
            "Same intensity scale as the input V4 FITS.",
        ],
    )
    raw = nd.read(t, "fields")
    fields = cv.warpAffine(
        raw, base.transform(2), (W // 2, H // 2), borderValue=(np.nan,) * 4
    )
    assert np.isfinite(fields).all()
    rgb = prestretch(fields)
    light, stretched, _ = nd.tint.j.sky(fields)
    np.testing.assert_allclose(nd.tint.j.stretch(rgb), stretched, rtol=0, atol=2e-7)
    del fields, light, stretched, _, raw
    b = np.empty_like(a)
    for i in range(3):
        plane = cv.resize(
            np.ascontiguousarray(rgb[:, :, i]), (W, H), interpolation=cv.INTER_LINEAR
        )
        b[i] = plane[::-1] * np.float32(1.0e-5)
        del plane
    del rgb
    export(
        out,
        SKY,
        hdr,
        b,
        [
            "L/Q nebula immediately before n159_coherence.stretch.",
            "2x2 fitted RGB upsampled bilinearly. Signed values kept.",
            "Includes sky correction and spike cleanup. No display wavelets.",
            "Multiply by 1e5 to recover working pre-stretch values.",
        ],
    )
    for i in range(3):
        np.add(a[i], b[i], out=a[i])
    del b
    export(
        out,
        BOTH,
        hdr,
        a,
        [
            "Direct float32 sum of N159_Nebula_RGB and N159_Stars_V4_RGB.",
            "No screen blend, clipping, white balance or display transfer.",
        ],
    )


def detail_layers(root, t, out):
    hdr = geometry(root)
    for band in nd.bands:
        raw = nd.read(t, band)
        a = np.multiply(raw[::-1], np.float32(1.0e-6), dtype=np.float32).astype(">f4")
        export(
            out / "Detail_inputs",
            band + "_Starless",
            hdr,
            a,
            [
                "Input to Q fine detail extraction. No detail filter applied.",
                "From 16_N159_linear/Bands, registered to the V4 grid.",
                "Siril working units. Includes subpixel shift and cubic resampling.",
            ],
            band,
        )
        del raw, a


def verify(root, out):
    orig = WCS(fits.getheader(root / REF), naxis=2)
    yy, xx = np.mgrid[0 : H - 1 : 19j, 0 : W - 1 : 17j]
    pts = np.c_[xx.ravel(), yy.ravel()]
    top = pts.copy()
    top[:, 1] = H - 1 - top[:, 1]
    inv = cv.invertAffineTransform(base.transform(1))
    old = top @ inv[:, :2].T + inv[:, 2]
    ref = orig.all_pix2world(old, 0)
    lines = []

    def load(name, mono=False):
        path = out / (name + ".fits")
        with fits.open(path, memmap=False) as hdus:
            hdus.verify("exception")
            p = hdus[0]
            assert p.header["BITPIX"] == -32 and p.header["STRETCH"] == "NONE"
            assert p.header["ROWORDER"] == "BOTTOM-UP"
            assert p.shape == ((H, W) if mono else (3, H, W))
            w = WCS(p.header, naxis=2)
            error = np.max(np.abs(w.all_world2pix(ref, 0) - pts))
            assert error < 1e-5
            v = p.data
            assert p.verify_checksum() == 1 and p.verify_datasum() == 1
            assert np.isfinite(v).all()
            lines.append(
                f"{name} {p.shape} float32 FITS checksum + datasum OK. All finite. Range [{v.min():.8g}, {v.max():.8g}]. WCS max axis error {error:.3g} px."
            )
            print(lines[-1], flush=True)
            return v

    for band in nd.bands:
        load(f"Detail_inputs/{band}_Starless", True)
    total = load(STARS)
    sky = load(SKY)
    for i in range(3):
        for y in range(0, H, 192):
            a = total[i, y : y + 192]
            np.add(a, sky[i, y : y + 192], out=a)
    del sky, a
    combined = load(BOTH)
    for i in range(3):
        for y in range(0, H, 192):
            assert np.array_equal(total[i, y : y + 192], combined[i, y : y + 192])
    lines.append(
        "Full float32 sum verified exactly for all RGB samples. Checked WCS on a 17 x 19 grid including the four corners."
    )
    (out / "validation.txt").write_text("\n".join(lines) + "\n", encoding="utf8")
    print(lines[-1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    dest = args.out or args.root / "27_N159_linear"
    cv.setNumThreads(6)
    if not args.verify_only:
        with tempfile.TemporaryDirectory(prefix="n159_lin_", dir=Path.home()) as work:
            t = Path(work)
            base.prepare(args.root, t)
            main_layers(args.root, t, dest)
            for band in nd.bands:
                nd.extract(args.root, t, band)
            detail_layers(args.root, t, dest)
    verify(args.root, dest)
