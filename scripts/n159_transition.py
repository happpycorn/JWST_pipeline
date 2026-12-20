"""Local red/blue transition treatment for the N159 V2 starless working FITS."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from astropy.io import fits

SL = "SL.fits"
LIN = "N159_Nebula_Q_linear_RGB.fits"
FILES = {
    SL: "SL_V2_transition_stretched.fits",
    LIN: "N159_Nebula_transition_linear_RGB.fits",
}
H, W = 11616, 10400
HH, WW = 5248, 6240


def lum(p):
    return 0.39 * p[0] + 0.43 * p[1] + 0.18 * p[2]


def blur(p, s):
    h, w = p.shape
    step = s / 4
    low = cv.resize(p, (round(w / step), round(h / step)), interpolation=cv.INTER_AREA)
    return cv.resize(
        cv.GaussianBlur(low, (0, 0), 4), (w, h), interpolation=cv.INTER_CUBIC
    )


def mix(s):
    return 0.125 * s + 0.235 * blur(s, 28) + 0.37 * blur(s, 68) + 0.27 * blur(s, 156)


def feather(j):
    y, x = np.ogrid[j.start : j.stop, :WW]
    dist = np.hypot((x - 2950) / 2580, (y - 2820) / 1780)
    a = np.clip((1.0 - dist) / 0.47, 0, 1)
    return a * a * a * (10 + a * (6 * a - 15))


def strips():
    for y in range(0, HH, 128):
        yield slice(y, min(y + 128, HH))


def correct(arr, display):
    # Read top-down for coordinates, preserve bottom-up FITS storage.
    patch = arr[:, ::-1, :WW][:, :HH]
    orig = patch.astype("f")
    y = lum(orig)
    scaled = y if display else np.hypot(y, 2.5e-7)
    x = mix((orig[0] - orig[2]) / scaled)
    e = mix((orig[1] - 0.5 * (orig[0] + orig[2])) / scaled)
    log = np.log(np.maximum(y, 1e-6) if display else np.maximum(y, 1.5e-7))
    m = blur(log, 72)
    # Only adjust middle spatial scales. Leave the high-frequency residual.
    contrast = 0.30 * (blur(log, 8) - m) + 0.21 * (m - blur(log, 220))
    del log, m
    for j in strips():
        f = feather(j)
        if not f.any():
            continue
        yy = y[j].astype("d")
        u = x[j].astype("d") + 0.052
        u = 1.42 * u / np.sqrt(1 + 0.72 * u * u)
        v = np.clip(e[j], -0.05 - 0.20 * np.abs(u), 0.24 * np.abs(u))
        mid = -0.105 * u - 0.43 * v
        off = np.stack([mid + 0.5 * u, mid + v, mid - 0.5 * u])
        col = 0.84 * f
        offset = (1 - col) * (orig[:, j] - yy) + col * off * np.maximum(yy, 0)
        strength = f * (0.68 if display else 0.62)
        gain = np.exp(-0.16 * np.tanh(strength * contrast[j] / 0.16))
        val = yy * gain
        if display:
            val = np.minimum(val, 1)
        offset *= gain
        room = val if display else val - np.minimum(orig[:, j].min(axis=0), 0)
        scale = np.minimum(
            1, np.maximum(room, 0) / np.maximum(-offset.min(axis=0), 1e-30)
        )
        if display:
            scale = np.minimum(scale, (1 - val) / np.maximum(offset.max(axis=0), 1e-30))
        result = val + offset * scale
        if display:
            result = np.clip(result, 0, 1)
        np.copyto(patch[:, j], result, where=f > 0, casting="unsafe")
    assert np.isfinite(patch).all()


def export(src, out, key):
    dest = out / FILES[key]
    if dest.exists():
        raise FileExistsError(dest)
    out.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(".part")
    with fits.open(src / key, memmap=True, mode="denywrite") as f:
        data = f[0].data.copy()
        assert data.shape == (3, H, W) and f[0].header["ROWORDER"] == "BOTTOM-UP"
        display = key == SL
        correct(data, display)
        print(key, "corrected", flush=True)
        h = fits.getheader(src / LIN)
        h.remove("HISTORY", remove_all=True, ignore_missing=True)
        for note in f[0].header.get("HISTORY", []):
            h["HISTORY"] = note
        h["LAYER"] = dest.stem
        h["STRETCH"] = "APPLIED" if display else "NONE"
        h.add_history("Source 30_N159_linear_Q/" + key)
        h.add_history("N159 31. Upper left feathered ellipse, x=2950 y=2820 top down.")
        h.add_history("Radii 2580/1780 px. Chroma mix and mild mid-scale attenuation.")
        h.add_history("No changes outside ellipse. Relative values, not photometry.")
        hdus = fits.HDUList(
            [fits.PrimaryHDU(data, header=h)] + [u.copy() for u in f[1:]]
        )
        hdus.writeto(tmp, overwrite=True, checksum=True)
    tmp.replace(dest)
    print("saved", dest, flush=True)


def stats(p):
    a = p[:, 1750:3950, 1300:4200].astype("f")
    y = lum(a)
    y = np.maximum(y, 0.02 * y.mean())
    x = (a[0] - a[2]) / y
    lg = np.log(y)
    return np.array(
        [
            (blur(x, 32) - blur(x, 130)).std(),
            (blur(lg, 8) - blur(lg, 72)).std(),
            (lg - blur(lg, 4)).std(),
        ]
    )


def verify(src, out, key):
    name = FILES[key]
    with (
        fits.open(src / key, memmap=True) as before,
        fits.open(out / name, memmap=False) as after,
    ):
        old = before[0].data[:, ::-1]
        p = after[0]
        a = p.data[:, ::-1]
        after.verify("exception")
        assert p.verify_checksum() == p.verify_datasum() == 1
        assert (
            a.dtype == np.dtype(">f4") and a.shape == old.shape and np.isfinite(a).all()
        )
        ref = fits.getheader(src / LIN)
        for k in [
            "ROWORDER",
            "CRVAL1",
            "CRVAL2",
            "CRPIX1",
            "CRPIX2",
            "CD1_1",
            "CD1_2",
            "CD2_1",
            "CD2_2",
        ]:
            assert p.header[k] == ref[k]
        if key == SL:
            assert np.array_equal(before[1].data, after[1].data)
            assert a.min() >= 0 and a.max() <= 1.0
        changed = 0
        for y in range(0, H, 128):
            j = slice(y, min(y + 128, H))
            diff = np.any(a[:, j] != old[:, j], axis=0)
            if y < HH:
                assert not diff[:, WW:].any()
                assert not diff[:, :WW][feather(j) == 0].any()
            else:
                assert not diff.any()
            changed += int(diff.sum())
        metrics = (stats(a) / stats(old) - 1) * 100
        msg = f"{name} OK. FITS checksum, datasum, geometry, range and finite samples verified. Pixels changed: {changed}, outside ellipse: 0.\nUpper left ROI change (%) for normalized R-B, middle log Y, fine log Y: {metrics}."
        print(msg, flush=True)
        (out / (name + ".txt")).write_text(msg + "\n")


def proofs(src, out):
    from PIL import Image, ImageCms, ImageDraw, ImageFont

    font = ImageFont.truetype("/mnt/c/Windows/Fonts/msjhbd.ttc", 23)
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    old = fits.getdata(src / SL, memmap=True)[:, ::-1]
    new = fits.getdata(out / FILES[SL], memmap=True)[:, ::-1]
    jpg = cv.imread(str(src / "V2.jpg"))
    assert jpg.shape == (H, W, 3)
    for stars in [False, True]:
        grid = Image.new("RGB", (1500, 1010), "#0b1018")
        labels = (
            ["V2　原圖", "局部調整　含星點預估"]
            if stars
            else ["V2　原去星雲氣", "局部調整　去星雲氣"]
        )
        for k, label in enumerate(labels):
            ImageDraw.Draw(grid).text(
                (16 + 744 * k, 28), label, anchor="lm", font=font, fill="#edf3ff"
            )
        for row, (x, y, w, h) in enumerate(
            [(1050, 1510, 3660, 2340), (2470, 2020, 1830, 1170)]
        ):
            s = np.s_[y : y + h, x : x + w]
            a = old[:, s[0], s[1]].astype("f").transpose(1, 2, 0)
            b = new[:, s[0], s[1]].astype("f").transpose(1, 2, 0)
            if stars:
                # Screen-blend estimate, diagnostic only. No JPEG data in FITS.
                v = jpg[s][:, :, ::-1].astype("f") / 255
                b = v + (b - a) * np.clip((1 - v) / np.maximum(1 - a, 1 / 255), 0, 1)
                a = v
            for k, z in enumerate([a, b]):
                img = Image.fromarray(np.uint8(np.clip(z, 0, 1) * 255 + 0.5))
                grid.paste(
                    img.resize((732, 468), Image.Resampling.LANCZOS),
                    (12 + 744 * k, 56 + 480 * row),
                )
        dest = "V2_compare" if stars else "SL_compare"
        grid.save(out / (dest + ".jpg"), quality=98, subsampling=0, icc_profile=profile)
        grid.crop((0, 0, 1500, 536)).save(
            out / (dest + "_wide.jpg"), quality=98, subsampling=0, icc_profile=profile
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    cv.setNumThreads(6)
    src = args.root / "30_N159_linear_Q"
    out = args.out or args.root / "31_N159_transition"
    for key in FILES:
        if not args.verify_only:
            export(src, out, key)
        verify(src, out, key)
    proofs(src, out)
