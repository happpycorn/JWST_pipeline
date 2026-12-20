"""Undecimated B3 spline multiscale detail for N159, on the L colour base."""

import shutil
from pathlib import Path

import cv2 as cv
import n159_detail as nd
import numpy as np
import tifffile
from PIL import Image

W, H = nd.base.CW, nd.base.CH
LEVELS = (
    (0, 0.48, 0.047),
    (0, 0.99, 0.058),
    (0, 0.92, 0.076),
    (1, 0.71, 0.091),
    (1, 0.53, 0.112),
    (1, 0.37, 0.139),
    (2, 0.265, 0.16),
    (2, 0.155, 0.19),
)
PRESETS = {"O": (1.50, 0.63, 0.25), "P": (0.54, 1.35, 1.55)}
LABELS = {"M": "上一版", "O": "細絲優先", "P": "雲層優先"}


def smooth(a, step):
    """Separable à trous filter. Keep every sample at every level."""
    n, m = a.shape
    p = cv.copyMakeBorder(a, 0, 0, 2 * step, 2 * step, cv.BORDER_REFLECT_101)
    x = (
        6 * a
        + 4 * (p[:, step : step + m] + p[:, 3 * step : 3 * step + m])
        + p[:, :m]
        + p[:, 4 * step :]
    ) / 16
    del p
    p = cv.copyMakeBorder(x, 2 * step, 2 * step, 0, 0, cv.BORDER_REFLECT_101)
    return (
        6 * x
        + 4 * (p[step : step + n] + p[3 * step : 3 * step + n])
        + p[:n]
        + p[4 * step :]
    ) / 16


def split(light):
    a = np.log(light + 0.085)
    current = a
    check = np.zeros_like(a)
    parts = [np.zeros_like(a) for _ in range(3)]
    for index, (group, weight, cap) in enumerate(LEVELS):
        coarse = smooth(current, 1 << index)
        wave = current - coarse
        check += wave
        # Limit high-contrast responses. The coarse residual remains unchanged.
        parts[group] += weight * (wave / np.sqrt(1 + (wave / cap) ** 2))
        current = coarse
    error = np.max(np.abs(check + current - a))
    assert error < 2e-6
    print("Reconstruction max error", error, flush=True)
    return parts


def prepare_groups(d, t):
    light = nd.read(t, "light")
    keep = nd.protection(d)
    np.save(t / "protect.npy", keep)
    for i, z in enumerate(split(light)):
        np.save(t / f"wave{i}.npy", z)
    print("Groups ready", flush=True)


def arrays(t):
    return [
        nd.read(t, name)
        for name in ["L", "light", "protect", "wave0", "wave1", "wave2", *nd.bands]
    ]


def region(inputs, x, y, w, h):
    """Even native-grid crop with a halo for the filters and bilinear interpolation."""
    rgb, light, keep, small, medium, large, *bands = inputs
    assert all(v % 2 == 0 for v in (x, y, w, h))
    u, v = max(0, x - 24), max(0, y - 24)
    i, j = min(W, x + w + 24), min(H, y + h + 24)
    q = np.s_[v // 2 : j // 2, u // 2 : i // 2]
    r = np.s_[y - v : y - v + h, x - u : x - u + w]
    l = nd.up(light[q])
    native = nd.native(l, [b[v:j, u:i] for b in bands])
    guard = nd.up(keep[q])[r]
    layers = [nd.up(small[q])[r] + native[r], nd.up(medium[q])[r], nd.up(large[q])[r]]
    return nd.up(rgb[q])[r], l[r], guard, layers


def gain(l, guard, layers, values):
    correction = sum(v * layer for v, layer in zip(values, layers))
    return nd.strength(l, correction) * guard


def render(d, t, out, *, presets=PRESETS):
    out.mkdir(exist_ok=True, parents=True)
    inp = arrays(t)
    stars = cv.warpAffine(
        nd.read(t, "stars"), nd.base.transform(1), (W, H), flags=cv.INTER_CUBIC
    )
    full = {k: np.empty((H, W, 3), np.uint16) for k in presets}
    previews = {k: np.empty((H // 4, W // 4, 3), np.uint8) for k in presets}
    for y in range(0, H, 192):
        size = min(192, H - y)
        sky, l, guard, layers = region(inp, 0, y, W, size)
        s = stars[y : y + size].astype("f") / 65535
        for k, values in presets.items():
            z = nd.scale(sky, gain(l, guard, layers, values), 1.0)
            z += (1 - z) * s
            assert np.isfinite(z).all() and z.min() >= 0 and z.max() <= 1.000001
            full[k][y : y + size] = np.uint16(z * 65535 + 0.5)
            small = cv.resize(
                z**1.9, (W // 4, len(z) // 4), interpolation=cv.INTER_AREA
            ) ** (1 / 1.9)
            previews[k][y // 4 : y // 4 + len(small)] = np.uint8(small * 255 + 0.5)
        if y % 1920 == 0:
            print("Row", y, flush=True)
    for k in presets:
        stem = out / f"N159_{k}"
        Image.fromarray(previews[k]).save(
            stem.with_suffix(".jpg"),
            quality=96,
            subsampling=0,
            icc_profile=nd.base.icc(),
        )
        tifffile.imwrite(
            stem.with_suffix(".tif"),
            full[k],
            photometric="rgb",
            iccprofile=nd.base.icc(),
            metadata=None,
            description=f"N159 JWST 5114 | V4 stars | L colour | B3 wavelets {k} | stretched sRGB",
        )
        print("Exported", k, flush=True)


def crops(d, t, out, *, labels=LABELS, presets=PRESETS, references=None):
    import base64
    import json
    from io import BytesIO

    from PIL import ImageDraw, ImageFont

    def url(im):
        stream = BytesIO()
        im.save(stream, format="JPEG", quality=96, subsampling=0)
        return "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode()

    inp = arrays(t)
    prev = nd.shape(inp[1]) if "M" in labels else None
    if references is None:
        references = {"M": d / "24_N159_detail"}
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
    for col, (k, name) in enumerate(labels.items()):
        for sheet in sheets.values():
            ImageDraw.Draw(sheet).text(
                (16 + col * 564, 30),
                k + "    " + name,
                font=font,
                fill="#edf3ff",
                anchor="lm",
            )
        path = references.get(k, out) / f"N159_{k}.tif"
        if path.parent != out:
            shutil.copyfile(path.with_suffix(".jpg"), out / f"N159_{k}.jpg")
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
        for i, (_, x, y) in enumerate(nd.AREAS):
            s = np.s_[y - 530 : y + 530, x - 920 : x + 920]
            q = np.s_[y // 2 - 267 : y // 2 + 267, x // 2 - 462 : x // 2 + 462]
            sky, l, guard, parts = region(inp, x - 920, y - 530, 1840, 1060)
            if k == "M":
                nat = parts[0] - nd.up(inp[3][q])[4:-4, 4:-4]
                delta = nd.strength(l, nd.up(prev[q])[4:-4, 4:-4] + nat) * guard
            else:
                delta = gain(l, guard, parts, presets[k])
            starless = nd.scale(sky, delta, 1.0)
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
            out / (n + ".jpg"), quality=98, subsampling=0, icc_profile=nd.base.icc()
        )
        if n == "Clouds":
            sheet.crop((0, 0, sheet.width, 720)).save(
                out / "Ridges.jpg", quality=98, subsampling=0, icc_profile=nd.base.icc()
            )
    nd.base.sheets(out, {k: [] for k in labels}, labels)
    return json.dumps(data, ensure_ascii=False)


def viewer(out, data):
    template = Path(__file__).with_name("n159_detail.html").read_text(encoding="utf8")
    (out / "N159_compare.html").write_text(
        template.replace("__DATA__", data), encoding="utf8"
    )


def mixer(t, out):
    import base64
    import json
    import zlib

    inp = arrays(t)
    w, h = 1400, 824
    data = {"w": w, "h": h, "presets": {"L": (0, 0, 0), **PRESETS}, "areas": []}
    for name, x, y in nd.AREAS[:3]:
        sky, l, guard, parts = region(inp, x - w // 2, y - h // 2, w, h)
        protected = nd.strength(l, np.full_like(l, 10)) * guard / 0.18
        packed = np.empty((h, w, 7), np.uint8)
        packed[:, :, :3] = np.rint(sky * 255)
        for i, layer in enumerate(parts):
            packed[:, :, 3 + i] = np.clip(np.rint(layer * 640) + 128, 0, 255)
        packed[:, :, 6] = np.rint(protected * 255)
        data["areas"].append(
            [name, base64.b64encode(zlib.compress(packed.tobytes(), 3)).decode()]
        )
    html = Path(__file__).with_name("n159_mixer.html").read_text(encoding="utf8")
    (out / "N159_mixer.html").write_text(
        html.replace("__DATA__", json.dumps(data, ensure_ascii=False)), encoding="utf8"
    )


if __name__ == "__main__":
    import argparse
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or args.root / "25_N159_wavelets"
    cv.setNumThreads(6)
    with tempfile.TemporaryDirectory(prefix="n159_wave_", dir=Path.home()) as work:
        t = Path(work)
        nd.prepare(args.root, t)
        prepare_groups(args.root, t)
        render(args.root, t, out)
        viewer(out, crops(args.root, t, out))
        mixer(t, out)
