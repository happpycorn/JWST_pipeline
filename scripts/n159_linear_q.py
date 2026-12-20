"""N159: transfer Q detail into an unstretched 29 RGB working master."""

from pathlib import Path

import cv2 as cv
import n159_balance as balance
import n159_detail as nd
import n159_smooth_chroma as ch
import n159_wavelets as wave
import numpy as np
from astropy.io import fits

W, H = wave.W, wave.H
PARAMS = balance.SELECTED["Q"]
REF = "N159_Nebula_RGB.fits"
BANDS = [k + "_Starless.fits" for k in nd.bands]
MASTER = "N159_Nebula_Q_linear_RGB.fits"
COMBINED = "N159_Combined_Q_linear_RGB.fits"
GAIN = "Q_gain.fits"


def inverse_pairs(a):
    # In cv.resize 2x, each internal pair is (3a+b)/4, (a+3b)/4.
    q = np.empty((len(a) // 2, a.shape[1]), np.float32)
    q[0], q[-1] = a[0], a[-1]
    q[1:-1] = 1.5 * a[3:-1:2] - 0.5 * a[4::2]
    return q


def prepare(d, t):
    # Recover the fitted reference grid. It only controls the detail map.
    rgb = np.empty((H // 2, W // 2, 3), np.float32)
    with fits.open(t / REF, memmap=True) as f:
        for i in range(3):
            ref = f[0].data[i, ::-1].astype("f")
            half = inverse_pairs(inverse_pairs(ref).T).T
            err = np.max(abs(nd.up(half) - ref))
            print("Reference roundtrip", i, err, flush=True)
            assert err < 1e-9
            rgb[:, :, i] = half * 1e5
            del ref, half
    j = nd.tint.j

    def curve(x):
        return 0.012 + 0.987 * (x @ j.Y) ** 1.145

    ref = j.stretch(rgb)
    l = curve(ref)
    np.save(t / "light.npy", l)
    slope = (curve(j.stretch(rgb * 1.02)) - curve(j.stretch(rgb * 0.98))) / (0.04 * l)
    np.save(t / "slope.npy", slope)
    del rgb, slope
    broad = 0.22 * ref + 0.32 * j.coarse(ref, 4) + 0.46 * j.coarse(ref, 52 / 3)
    del ref
    high = np.empty_like(l)
    for i in range(0, H // 2, 128):
        s = slice(i, i + 128)
        high[s] = nd.tint.mix(l[s], None, broad[s], "L").max(axis=2)
    np.save(t / "high.npy", high)
    del high, broad, l
    wave.prepare_groups(d, t)


def inputs(t):
    fields = [
        nd.read(t, k)
        for k in ("light", "slope", "high", "protect", "wave0", "wave1", "wave2")
    ]
    bands = [fits.getdata(t / k, memmap=True)[::-1] for k in BANDS]
    return fields, bands


def details(data, x, y, w, h):
    assert not any(k % 2 for k in (x, y, w, h))
    fields, bands = data
    x0, y0 = max(0, x - 24), max(0, y - 24)
    x1, y1 = min(W, x + w + 24), min(H, y + h + 24)
    s = np.s_[y0 // 2 : y1 // 2, x0 // 2 : x1 // 2]
    r = np.s_[y - y0 : y - y0 + h, x - x0 : x - x0 + w]
    l = nd.up(fields[0][s])
    native = nd.native(l, [b[y0:y1, x0:x1].astype("f") * 1e6 for b in bands])[r]
    slope, high, guard, fine, mid, large = [nd.up(a[s])[r] for a in fields[1:]]
    correction = wave.gain(l[r], guard, [fine + native, mid, large], PARAMS)
    # As in Q, attenuate positive corrections near the brightest channel's limit.
    positive = np.expm1(np.maximum(correction, 0))
    safe = np.log1p(
        positive / np.hypot(1, high * positive / np.maximum(1 - high, 1e-6))
    )
    return np.minimum(correction, 0) + safe, slope, native, l[r], guard


def linear_gain(delta, slope, cap=0.32):
    # Convert local log contrast back to input units using the reference
    # curve's log slope. Bound the conversion near the toe and shoulder.
    adjusted = delta / np.maximum(0.35, slope)
    return np.exp(cap * np.tanh(adjusted / cap))


def write(out, name, header, arr):
    h = header.copy()
    for key in ["HISTORY", "CHECKSUM", "DATASUM"]:
        h.remove(key, ignore_missing=True, remove_all=True)
    h["LAYER"] = Path(name).stem
    h["STRETCH"] = "NONE"
    h["HISTORY"] = "JWST 5114 N159. Relative working values, not for photometry."
    h["HISTORY"] = "29 smooth RGB x Q gain. No global tone curve applied to output."
    h["HISTORY"] = "Q: 8 B3 wavelet planes. Groups 1-3/4-6/7-8 at 1.08/1.13/1.55."
    h["HISTORY"] = "Native F300M, F335M, F360M common detail included in group 1."
    h["HISTORY"] = "Faint sky, bright stars and highlights protected."
    h["HISTORY"] = "Local log response compensation. Absolute log gain below 0.32."
    if name == GAIN:
        h.remove("COLORSPC", ignore_missing=True)
        h["BUNIT"] = "1"
        h["HISTORY"] = (
            "Dimensionless factor on nebula only. Unity leaves input unchanged."
        )
    if name == COMBINED:
        h["HISTORY"] = "Unmodified V4 stars added after nebula enhancement."
    dest = out / name
    if dest.exists():
        raise FileExistsError(dest)
    tmp = dest.with_suffix(".part")
    fits.writeto(tmp, arr, h, checksum=True, overwrite=True)
    tmp.replace(dest)
    print("Saved", name, flush=True)


def render(t, out):
    out.mkdir(parents=True, exist_ok=True)
    hdr = fits.getheader(t / ch.NEW)
    keys = [
        "ROWORDER",
        "CRPIX1",
        "CRPIX2",
        "CRVAL1",
        "CRVAL2",
        "CD1_1",
        "CD1_2",
        "CD2_1",
        "CD2_2",
        "NAXIS1",
        "NAXIS2",
        "STRETCH",
    ]
    for name in (REF, *BANDS, ch.STARS):
        h = fits.getheader(t / name)
        assert all(h[k] == hdr[k] for k in keys)
    data = inputs(t)
    gains = np.empty((H, W), dtype=">f4")
    for y in range(0, H, 192):
        h = min(H - y, 192)
        delta, slope, _native, l, _guard = details(data, 0, y, W, h)
        fac = linear_gain(delta, slope)
        assert np.all(fac[l <= 0.078] == 1) and np.isfinite(fac).all()
        gains[H - y - h : H - y] = fac[::-1]
        if y % 1920 == 0:
            print("row", y, flush=True)
    print(
        "gain min/max and unity pixels",
        gains.min(),
        gains.max(),
        np.sum(gains == 1),
        flush=True,
    )
    del data
    write(out, GAIN, hdr, gains)
    result = np.empty((3, H, W), dtype=">f4")
    with fits.open(t / ch.NEW, memmap=True) as f:
        for j in ch.strips():
            np.multiply(f[0].data[:, j], gains[j], out=result[:, j])
    write(out, MASTER, hdr, result)
    with fits.open(t / ch.STARS, memmap=True) as f:
        for j in ch.strips():
            np.add(result[:, j], f[0].data[:, j], out=result[:, j])
    write(out, COMBINED, hdr, result)


def screen(a):
    y = ch.light(a)
    # Same linked preview on both versions. Never written into the FITS.
    s = nd.tint.j.stretch(y * 1.0e5)
    return (s * (1 + 0.88 * (a - y) / np.maximum(y, 4.0e-7))).transpose(1, 2, 0)


def compare(t, out, old, new, gains):
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype("/mnt/c/Windows/Fonts/msjhbd.ttc", 23)

    def sheet(n):
        grid = Image.new("RGB", (1396, 60 + n * 366), "#0c111a")
        draw = ImageDraw.Draw(grid)
        for k, label in enumerate(["29　原線性雲氣", "30　加入三波段細節與八層小波"]):
            draw.text((16 + 692 * k, 30), label, anchor="lm", font=font, fill="#f1f5ff")
        return grid

    panel = sheet(3)
    check = sheet(2)
    zoom = sheet(3)
    data = inputs(t)
    metrics = []
    for i, (title, cx, cy) in enumerate(nd.AREAS):
        x, y = cx - 728, cy - 380
        s = np.s_[y : y + 760, x : x + 1456]
        delta, slope, native, _l, _guard = details(data, x, y, 1456, 760)
        diff = np.max(np.abs(linear_gain(delta, slope) - gains[::-1][s]))
        assert diff < 3e-6, diff
        rows = []
        for col, v in enumerate([old, new]):
            a = v[:, ::-1][:, s[0], s[1]].astype("f")
            b = screen(a)
            bright = b @ nd.tint.j.Y
            sm = cv.resize(bright, (364, 190), interpolation=cv.INTER_AREA)
            broad = nd.blur(sm, 9)
            rows.append(
                [
                    np.std(bright - nd.blur(bright, 4)),
                    np.std(broad - nd.blur(broad, 30)),
                ]
            )
            pic = Image.fromarray(np.uint8(255 * np.clip(b, 0, 1) + 0.5))
            reduced = pic.resize((680, 354), Image.Resampling.LANCZOS)
            if i < 3:
                panel.paste(reduced, (12 + 692 * col, 60 + i * 366))
                zoom.paste(
                    pic.crop((388, 203, 1068, 557)), (12 + 692 * col, 60 + i * 366)
                )
            else:
                check.paste(reduced, (12 + 692 * col, 60 + (i - 3) * 366))
        pct = (np.asarray(rows[1]) / rows[0] - 1) * 100
        line = f"{title} | fine {pct[0]:+.2f}% | broad {pct[1]:+.2f}% | native residual RMS {native.std():.6g} | independent crop max gain deviation {diff:.6g}"
        metrics.append(line)
        print(line, flush=True)
    for name, im in [
        ("Compare", panel),
        ("Native", zoom),
        ("Check", check),
        ("Before_after", panel.crop((0, 0, 1396, 792))),
    ]:
        im.save(
            out / (name + ".jpg"), quality=98, subsampling=0, icc_profile=nd.base.icc()
        )
    return metrics


def verify(t, out):
    ref = fits.getheader(t / ch.NEW)
    logs = []

    def read(name):
        with fits.open(out / name, memmap=False) as f:
            f.verify("exception")
            h = f[0]
            rgb = h.data
            assert h.verify_checksum() == h.verify_datasum() == 1
            assert rgb.shape == (
                (H, W) if name == GAIN else (3, H, W)
            ) and rgb.dtype == np.dtype(">f4")
            for k in [
                "ROWORDER",
                "CRPIX1",
                "CRPIX2",
                "CRVAL1",
                "CRVAL2",
                "CD1_1",
                "CD1_2",
                "CD2_1",
                "CD2_2",
                "CTYPE1",
                "CTYPE2",
                "STRETCH",
            ]:
                assert h.header[k] == ref[k]
            assert np.isfinite(rgb).all()
            msg = f"{name} float32 FITS checksum, datasum, finite and geometry OK. Min {rgb.min():.8g}, max {rgb.max():.8g}."
            print(msg, flush=True)
            logs.append(msg)
            return rgb

    gains = read(GAIN)
    assert gains.min() > 0 and gains.max() < 1.38
    new = read(MASTER)
    with fits.open(t / ch.NEW, memmap=True) as f:
        old = f[0].data
        for j in ch.strips():
            assert np.array_equal(new[:, j], old[:, j] * gains[j])
            assert np.array_equal(np.signbit(new[:, j]), np.signbit(old[:, j]))
            r, g, b = new[:, j]
            assert not (g > np.maximum(r, b)).any()
        logs.append(
            f"All RGB values equal v29 times gain. Signs intact. No G>max(R,B). Pixels at unity: {np.sum(gains == 1)}."
        )
        logs += compare(t, out, old, new, gains)
    del old, gains
    both = read(COMBINED)
    with fits.open(t / ch.STARS, memmap=True) as f:
        for j in ch.strips():
            assert np.array_equal(both[:, j], new[:, j] + f[0].data[:, j])
    logs.append("All combined samples equal enhanced nebula + unchanged V4 stars.")
    (out / "validation.txt").write_text("\n".join(logs) + "\n", encoding="utf8")
    print(logs[-1], flush=True)


if __name__ == "__main__":
    import argparse
    import shutil
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    d = args.root
    out = args.out or d / "30_N159_linear_Q"
    cv.setNumThreads(6)
    if not args.verify_only and any(
        (out / k).exists() for k in (MASTER, COMBINED, GAIN)
    ):
        raise FileExistsError(out)
    z = d / "27_N159_linear"
    sources = [
        z / REF,
        *[z / "Detail_inputs" / k for k in BANDS],
        d / "29_N159_linear_smooth" / ch.NEW,
        d / "28_N159_linear_L" / ch.STARS,
    ]
    with tempfile.TemporaryDirectory(prefix="n159_qfit_", dir=Path.home()) as tmp:
        t = Path(tmp)
        for f in sources:
            shutil.copyfile(f, t / f.name)
        prepare(d, t)
        if not args.verify_only:
            render(t, out)
        verify(t, out)
