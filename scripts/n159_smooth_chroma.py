"""Rebuild nebula chroma on a fixed multiscale grid, retaining per-pixel brightness."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from astropy.io import fits

OLD = "N159_Nebula_L_RGB.fits"
NEW = "N159_Nebula_L_smooth_RGB.fits"
BOTH = "N159_Combined_L_smooth_RGB.fits"
STARS = "N159_Stars_V4_RGB.fits"
SL = "SL_smooth_stretched.fits"
H, W = 11616, 10400
WEIGHTS = [0.14, 0.25, 0.37, 0.24]


def light(rgb):
    r, g, b = rgb
    return 0.39 * r + 0.43 * g + 0.18 * b


def smooth(plane):
    """Filter a whole colour coordinate at a time, without tile boundaries."""
    result = WEIGHTS[0] * plane
    for step, w in zip((3, 11, 32), WEIGHTS[1:]):
        reduced = cv.resize(
            plane, (round(W / step), round(H / step)), interpolation=cv.INTER_AREA
        )
        low = cv.GaussianBlur(reduced, (0, 0), 3)
        expanded = cv.resize(low, (W, H), interpolation=cv.INTER_CUBIC)
        expanded *= w
        result += expanded
        del expanded
    return result


def strips():
    for i in range(0, H, 128):
        yield np.s_[i : i + 128]


def rebuild(data, display):
    assert data.shape == (3, H, W)
    x = np.empty((H, W), "f")
    c = np.empty_like(x)
    for j in strips():
        r, g, b = data[:, j].astype("f")
        y = light((r, g, b))
        norm = np.maximum(y, 0.025) if display else np.hypot(y, 2.5e-7)
        x[j] = (r - b) / norm
        c[j] = (g - 0.5 * (r + b)) / norm
    x = smooth(x)
    c = smooth(c)
    print("Colour fields ready", display, flush=True)
    result = np.empty((3, H, W), dtype=">f4")
    for j in strips():
        rgb = data[:, j].astype("d")
        y = light(rgb)
        gain = (y if display else np.hypot(y, 8e-8)) * 1.075
        u = x[j].astype("d") * gain
        v = c[j].astype("d") * gain
        # Prevent mixed cool and warm colours producing a green stripe.
        v = np.minimum(v, 0.27 * np.abs(u))
        mid = -0.105 * u - 0.43 * v
        offsets = np.stack([mid + 0.5 * u, mid + v, mid - 0.5 * u])
        # Keep signed data and use one multiplier for both chroma coordinates.
        room = y if display else y - np.minimum(0, rgb.min(axis=0))
        factor = np.minimum(
            1.0, np.maximum(room, 0) / np.maximum(-offsets.min(axis=0), 1e-30)
        )
        if display:
            factor = np.minimum(
                factor, (1 - y) / np.maximum(offsets.max(axis=0), 1e-30)
            )
        result[:, j] = y + offsets * factor
    return result


def save(out, name, hdu, icc=None):
    dst = out / name
    if dst.exists():
        raise FileExistsError(dst)
    tmp = dst.with_suffix(".part")
    hdu.header["LAYER"] = dst.stem
    hdu.header["HISTORY"] = (
        "N159. Chroma-only resynthesis. Brightness weights .39/.43/.18."
    )
    hdu.header["HISTORY"] = (
        "Whole-frame normalized R-B and G-(R+B)/2, no spatial masks."
    )
    hdu.header["HISTORY"] = (
        "Weights .14/.25/.37/.24 at original and approx 9/33/96 px sigma."
    )
    hdu.header["HISTORY"] = (
        "Chroma gain 1.075. Limited green excess and out-of-range values."
    )
    if name == BOTH:
        hdu.header["HISTORY"] = (
            "Linear sum with unmodified V4 RGB stars after chroma correction."
        )
    hdus = fits.HDUList([hdu] if icc is None else [hdu, icc])
    hdus.writeto(tmp, overwrite=True, checksum=True)
    tmp.replace(dst)
    print("Saved", name, flush=True)


def render(src, out, display):
    out.mkdir(exist_ok=True, parents=True)
    with fits.open(src / ("SL.fits" if display else OLD), memmap=True) as f:
        corrected = rebuild(f[0].data, display)
        hdr = fits.getheader(src / OLD)
        hdr.remove("HISTORY", remove_all=True, ignore_missing=True)
        if display:
            hdr["STRETCH"] = "APPLIED"
            hdr["HISTORY"] = "Input SL.fits, user-stretched in Siril, before stars."
            for item in f[0].header.get("HISTORY", []):
                hdr["HISTORY"] = item
            icc = (
                f[1].copy()
                if len(f) > 1 and f[1].name.lower() == "iccprofile"
                else None
            )
            save(out, SL, fits.PrimaryHDU(corrected, header=hdr), icc)
        else:
            hdr["STRETCH"] = "NONE"
            hdr["HISTORY"] = (
                "27/28 N159 L-tone working data. Unstretched, not for photometry."
            )
            save(out, NEW, fits.PrimaryHDU(corrected, header=hdr))
            with fits.open(src / STARS, memmap=True) as s:
                for j in strips():
                    np.add(corrected[:, j], s[0].data[:, j], out=corrected[:, j])
            save(out, BOTH, fits.PrimaryHDU(corrected, header=hdr))


def check(src, out, display):
    name = SL if display else NEW
    source = "SL.fits" if display else OLD

    def read(file):
        with fits.open(out / file, memmap=False) as hd:
            hd.verify("exception")
            h = hd[0]
            data = h.data
            assert h.verify_checksum() == h.verify_datasum() == 1
            assert data.shape == (3, H, W) and data.dtype == np.dtype(">f4")
            assert h.header["STRETCH"] == ("APPLIED" if display else "NONE")
            ref = fits.getheader(src / OLD)
            for key in (
                "ROWORDER",
                "CRPIX1",
                "CRPIX2",
                "CRVAL1",
                "CRVAL2",
                "CD1_1",
                "CD1_2",
                "CD2_1",
                "CD2_2",
            ):
                assert h.header[key] == ref[key]
            if len(hd) > 1:
                assert np.array_equal(hd[1].data, fits.getdata(src / source, 1))
            return data

    v = read(name)
    err = 0
    green = 0
    bad = 0
    with fits.open(src / source, memmap=True) as hd:
        orig = hd[0].data
        for j in strips():
            rgb = v[:, j].astype("d")
            old = orig[:, j].astype("d")
            assert np.isfinite(rgb).all()
            err = max(err, float(np.max(abs(light(old) - light(rgb)))))
            green += np.sum(rgb[1] > np.maximum(rgb[0], rgb[2]))
            bad += np.sum((old.min(axis=0) >= 0) & (rgb.min(axis=0) < 0))
    report = [
        f"{name}: checksum, datasum, WCS, shape, finite samples OK.",
        f"Maximum absolute brightness error {err:.8g}. Green dominant {green}. New negative pixels {bad}.",
    ]
    print(*report, flush=True)
    assert err < (6e-8 if display else 1e-10) and green == 0
    if display:
        assert v.min() >= -1e-7 and v.max() <= 1.0000001
    else:
        total = read(BOTH)
        with fits.open(src / STARS, memmap=True) as hd:
            for j in strips():
                assert np.array_equal(total[:, j], v[:, j] + hd[0].data[:, j])
        report.append(f"{BOTH}: checksum, geometry and all float32 additions OK.")
    (out / (name + ".txt")).write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    cv.setNumThreads(5)
    src = args.root / "28_N159_linear_L"
    dest = args.out or args.root / "29_N159_linear_smooth"
    for display in [True, False]:
        if not args.verify_only:
            render(src, dest, display)
        check(src, dest, display)
