"""N159 display detail from L lightness and native-grid, cross-band structure."""

import shutil
from pathlib import Path

import cv2 as cv
import n159_palettes as base
import n159_tint as tint
import numpy as np
import tifffile
from astropy.io import fits
from PIL import Image


def extract(d, t, b):
    src = d / "16_N159_linear/Bands" / (b + "_Starless.fits")
    with fits.open(src, memmap=True) as f:
        p = f[0]
        assert (
            p.shape == (base.H, base.W)
            and p.header["BITPIX"] == -32
            and p.header.get("BSCALE", 1) == 1
            and p.header.get("BZERO", 0) == 0
        )
        start = p.fileinfo()["datLoc"]
    with src.open("rb", buffering=0) as fd:
        fd.seek(start)
        a = np.fromfile(fd, dtype=">f4", count=base.H * base.W).reshape(base.H, base.W)
    a.byteswap(inplace=True)
    v = a.view("f")
    v *= 1e6
    matrix = base.transform(1)
    shift = base.nc.SHIFT[base.nc.NAMES.index(b)]
    matrix[:, 2] -= matrix[:, :2] @ np.array(shift)
    raw = cv.warpAffine(
        v, matrix, (base.CW, base.CH), flags=cv.INTER_CUBIC, borderValue=np.nan
    )
    del a, v
    print(
        b,
        "invalid",
        np.sum(~np.isfinite(raw)),
        np.nanpercentile(raw[::12, ::12], [0.5, 50, 95, 99.9]),
        flush=True,
    )
    np.save(t / (b + ".npy"), raw)


def prepare(d, t):
    for name in bands:
        extract(d, t, name)
    base.prepare(d, t)
    raw = np.load(t / "fields.npy", mmap_mode="r")
    band = cv.warpAffine(
        raw, base.transform(2), (base.CW // 2, base.CH // 2), borderValue=(np.nan,) * 4
    )
    assert np.isfinite(band).all()
    del raw
    light, _, broad = tint.j.sky(band)
    del _, band
    np.save(t / "light.npy", light)
    rgb = np.lib.format.open_memmap(
        t / "L.npy", mode="w+", shape=broad.shape, dtype="f"
    )
    for y in range(0, len(light), 160):
        s = slice(y, y + 160)
        rgb[s] = tint.mix(light[s], None, broad[s], "L")
    rgb.flush()
    del rgb, broad, light
    print("L ready", flush=True)
    base.star_cache(t)


def blur(v, sigma):
    return cv.GaussianBlur(v, (0, 0), sigma)


def box(v, r):
    return cv.boxFilter(v, -1, (2 * r + 1, 2 * r + 1))


def guided_residual(a, r, eps):
    # Edge-preserving detail from a self-guided filter.
    mu = box(a, r)
    var = np.maximum(box(a * a, r) - mu * mu, 0)
    keep = eps**2 / (var + eps**2)
    return a * box(keep, r) - box(mu * keep, r)


def shape(l):
    a = np.log(l + 0.085)
    low = blur(a, 0.75)
    fine = low - blur(a, 2.0)
    d1 = guided_residual(low, 7, 0.112)
    d2 = guided_residual(low, 25, 0.182)
    d3 = guided_residual(low, 87, 0.27)
    d4 = guided_residual(low, 206, 0.36)
    return 0.31 * fine + 0.25 * d1 + 0.19 * d2 + 0.14 * d3 + 0.098 * d4


def native(light, bands):
    # Estimates of the common, high frequency part of the native data.
    a, b, c = [np.arcsinh(x / y) for x, y in zip(bands, (10.0, 24.0, 15.0))]
    a, b, c = [blur(v, 0.73) - blur(v, 2.55) for v in (a, b, c)]
    f = 0.28 * a + 0.39 * b + 0.33 * c
    ref = np.log(light + 0.085)
    ref = blur(ref, 0.55) - blur(ref, 2.55)
    energy = box(f * f, 8) + 0.00007
    power = box(ref * ref, 8) + 0.000043
    support = np.clip(box(ref * f, 8) / np.sqrt(power * energy), 0, 1)
    agree = np.clip(
        box(b * c, 8) / np.sqrt((box(b * b, 8) + 0.00005) * (box(c * c, 8) + 0.00005)),
        0,
        1,
    )
    out = 1.12 * f * np.sqrt(power / energy) * support * agree
    return 0.037 * np.tanh(out / 0.037)


def strength(light, d):
    return (0.50 - 0.50 * np.cos(np.pi * np.clip((light - 0.078) / 0.19, 0, 1))) * (
        0.18 * np.tanh(d / 0.18)
    )


def scale(rgb, delta, amount):
    fac = np.exp(amount * delta)
    high = np.max(rgb, axis=2)
    plus = np.maximum(fac - 1, 0)
    fac = np.minimum(fac, 1) + plus / np.sqrt(
        1 + (high * plus / np.maximum(1 - high, 1e-6)) ** 2
    )
    return rgb * fac[:, :, None]


def read(t, z):
    return np.load(t / (z + ".npy"), mmap_mode="r")


bands = ["F300M", "F335M", "F360M"]

METHODS = {"M": 1.0, "N": 1.65}


def protection(d):
    # Fade the enhancement around known diffraction residuals. Never replace sky pixels.
    cat = np.loadtxt(d / "17_N159_stars/spikes.csv", delimiter=",")
    pos = cv.transform(cat[:, :2][None], base.transform(1))[0]
    keep = np.ones((base.CH // 2, base.CW // 2), "f")
    for (x, y), radius in zip(pos, cat[:, 2]):
        x, y = (x - 0.5) / 2, (y - 0.5) / 2
        sigma = radius * 0.21
        strength = base.smooth((radius - 78) / 60)
        if not strength:
            continue
        i, k = max(0, int(x - 4 * sigma)), min(keep.shape[1], int(x + 4 * sigma) + 1)
        j, m = max(0, int(y - 4 * sigma)), min(keep.shape[0], int(y + 4 * sigma) + 1)
        if i >= k or j >= m:
            continue
        yy, xx = np.ogrid[j:m, i:k]
        value = 1 - strength * np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / sigma**2)
        keep[j:m, i:k] = np.minimum(keep[j:m, i:k], value)
    return keep


def up(a):
    return cv.resize(a, None, fx=2, fy=2, interpolation=cv.INTER_LINEAR)


def detail(d, t):
    light = read(t, "light")
    reference = shape(light)
    keep = protection(d)
    source = [read(t, name) for name in bands]
    w, h = base.CW, base.CH
    delta = np.lib.format.open_memmap(
        t / "delta.npy", mode="w+", dtype="f", shape=(h, w)
    )
    for y in range(0, h, 192):
        lo = max(y - 24, 0)
        hi = min(y + 192 + 24, h)
        half = slice(lo // 2, hi // 2)
        take = slice(y - lo, y - lo + 192)
        l = up(light[half])
        native_detail = native(l, [s[lo:hi] for s in source])
        z = strength(l, up(reference[half]) + native_detail) * up(keep[half])
        delta[y : y + 192] = z[take]
    delta.flush()
    assert np.isfinite(delta).all()
    print(
        "Log gain quantiles",
        np.percentile(delta[::3, ::3], [0.01, 1, 50, 99, 99.99]),
        flush=True,
    )


def chunks(rgb, delta):
    h = base.CH
    for y in range(0, h, 256):
        lo = max(0, y // 2 - 2)
        hi = min(h // 2, y // 2 + 130)
        sky = up(rgb[lo:hi])[y - 2 * lo : y - 2 * lo + 256]
        yield y, sky, delta[y : y + 256]


def render(d, t, out):
    out.mkdir(exist_ok=True, parents=True)
    w, h = base.CW, base.CH
    rgb = read(t, "L")
    delta = read(t, "delta")
    stars = cv.warpAffine(
        read(t, "stars"), base.transform(1), (w, h), flags=cv.INTER_CUBIC
    )
    print("Star layer ready", flush=True)
    full = np.empty((h, w, 3), np.uint16)
    for key, amount in METHODS.items():
        preview = np.empty((h // 4, w // 4, 3), np.uint8)
        for y, sky, gain in chunks(rgb, delta):
            z = scale(sky, gain, amount)
            s = stars[y : y + len(z)].astype("f") / 65535
            z += (1 - z) * s
            if not np.isfinite(z).all() or z.min() < 0 or z.max() > 1.000001:
                raise ValueError(y)
            full[y : y + len(z)] = np.uint16(z * 65535 + 0.5)
            small = cv.resize(
                z**1.9, (w // 4, len(z) // 4), interpolation=cv.INTER_AREA
            ) ** (1 / 1.9)
            preview[y // 4 : y // 4 + len(small)] = np.uint8(small * 255 + 0.5)
        stem = out / ("N159_" + key)
        Image.fromarray(preview).save(
            stem.with_suffix(".jpg"), quality=96, subsampling=0, icc_profile=base.icc()
        )
        tifffile.imwrite(
            stem.with_suffix(".tif"),
            full,
            photometric="rgb",
            iccprofile=base.icc(),
            metadata=None,
            description="N159 JWST 5114 | V4 stars | L colour | detail "
            + key
            + " | stretched sRGB",
        )
        print("Exported", key, flush=True)
    shutil.copyfile(d / "23_N159_color/N159_L.jpg", out / "N159_L.jpg")


LABELS = {"L": "原版", "M": "柔和增強", "N": "加強立體感"}
AREAS = [
    ("中央亮弧", 4720, 4840),
    ("右上細絲", 6800, 2100),
    ("左側暗雲", 2550, 5150),
    ("亮星周圍", 3964, 5796),
    ("暗背景", 1812, 9260),
]


def crops(d, t, out):
    import base64
    import json
    from io import BytesIO

    from PIL import ImageDraw, ImageFont

    def url(im):
        stream = BytesIO()
        im.save(stream, format="JPEG", quality=96, subsampling=0)
        return "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode()

    rgb = read(t, "L")
    delta = read(t, "delta")
    data = []
    font = ImageFont.truetype("/mnt/c/Windows/Fonts/msjhbd.ttc", 22)
    layout = {
        "Clouds": (552, 318, 3),
        "Detail": (552, 318, 3),
        "Native": (552, 318, 3),
        "Check": (552, 318, 2),
    }
    sheets = {
        n: Image.new("RGB", (3 * w + 48, 60 + rows * (h + 12)), "#0b1018")
        for n, (w, h, rows) in layout.items()
    }
    for col, (k, name) in enumerate(LABELS.items()):
        for sheet in sheets.values():
            ImageDraw.Draw(sheet).text(
                (16 + col * 564, 30),
                k + "    " + name,
                font=font,
                fill="#edf3ff",
                anchor="lm",
            )
        path = (d / "23_N159_color" if k == "L" else out) / f"N159_{k}.tif"
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            assert (
                page.shape == (11616, 10400, 3)
                and page.dtype == np.uint16
                and page.tags.get(34675)
            )
            full = page.asarray()
        jpg = (out / f"N159_{k}.jpg").read_bytes()
        preview = np.asarray(Image.open(BytesIO(jpg)))
        for row in [0, 4640, 11100]:
            down = cv.resize(
                (full[row : row + 400].astype("f") / 65535) ** 1.9,
                (2600, 100),
                interpolation=cv.INTER_AREA,
            ) ** (1 / 1.9)
            assert np.abs(255 * down - preview[row // 4 : row // 4 + 100]).mean() < 3
        dataset = {
            "key": k,
            "name": name,
            "images": [["data:image/jpeg;base64," + base64.b64encode(jpg).decode()]],
        }
        for i, (_, x, y) in enumerate(AREAS):
            s = np.s_[y - 530 : y + 530, x - 920 : x + 920]
            q = np.s_[y // 2 - 267 : y // 2 + 267, x // 2 - 462 : x // 2 + 462]
            starless = scale(up(rgb[q])[4:-4, 4:-4], delta[s], METHODS.get(k, 0.0))
            a = Image.fromarray(np.uint8(full[s] / 257 + 0.5))
            b = Image.fromarray(np.uint8(starless * 255 + 0.5))
            dataset["images"].append([url(a), url(b)])
            for mode, img in (
                [("Clouds", b), ("Detail", a), ("Native", a)]
                if i < 3
                else [("Check", a)]
            ):
                section = (
                    img.crop((644, 371, 1196, 689))
                    if mode == "Native"
                    else img.resize((552, 318), Image.Resampling.LANCZOS)
                )
                sheets[mode].paste(section, (12 + 564 * col, 60 + 330 * (i % 3)))
        del full
        data.append(dataset)
        print(k, "verified TIFF and preview", flush=True)
    for n, sheet in sheets.items():
        sheet.save(
            out / (n + ".jpg"), quality=98, subsampling=0, icc_profile=base.icc()
        )
        if n == "Clouds":
            sheet.crop((0, 0, sheet.width, 720)).save(
                out / "Ridges.jpg", quality=98, subsampling=0, icc_profile=base.icc()
            )
    base.sheets(out, {k: [] for k in LABELS}, LABELS)
    return json.dumps(data, ensure_ascii=False)


def viewer(out, data):
    template = Path(__file__).with_name("n159_detail.html").read_text(encoding="utf8")
    (out / "N159_detail.html").write_text(
        template.replace("__DATA__", data), encoding="utf8"
    )


if __name__ == "__main__":
    import argparse
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(6)
    out = args.out or args.root / "24_N159_detail"
    with tempfile.TemporaryDirectory(prefix="n159_depth_", dir=Path.home()) as work:
        t = Path(work)
        prepare(args.root, t)
        detail(args.root, t)
        render(args.root, t, out)
        viewer(out, crops(args.root, t, out))
