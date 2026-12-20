"""N159 false-colour diagnostics and display products using unstretched V4 working arrays."""

import argparse
import shutil
from pathlib import Path

import cv2 as cv
import n159_color as nc
import n159_starfield as sf
import numpy as np
from PIL import Image, ImageCms, ImageDraw, ImageFont

W, H = nc.WIDTH, nc.HEIGHT
CW, CH = 10400, 11616


def prepare(d, t):
    sources = [d / "16_N159_linear/Components" / (name + ".fits") for name in sf.FIELDS]
    sources += [
        d / "15_N159_color/blue_display_offset.fits",
        d / "17_N159_stars/Nebula_B_RGB.fits",
        d / "19_N159_stars/Stars_RGB.fits",
    ]
    for source in sources:
        dest = t / source.name
        if not dest.exists():
            shutil.copyfile(source, dest)
        if source.stat().st_size != dest.stat().st_size:
            raise ValueError(dest)
    cat = np.loadtxt(d / "17_N159_stars/spikes.csv", delimiter=",")
    np.savez(t / "accepted.npz", cat=cat, keep=np.ones(len(cat), bool))
    sf.core_clean(t)
    # Reuse the corrected short-wave contribution from the B blue plane.
    # This already includes the old geometric offset, also applied above.
    b, m, r, p = [np.load(t / (name + ".npy"), mmap_mode="r") for name in sf.FIELDS]
    corrected = sf.load(t, "Nebula_B_RGB")[2]
    a = np.lib.format.open_memmap(
        t / "fields.npy", mode="w+", shape=(nc.NY, nc.NX, 4), dtype="f"
    )
    for y in range(0, nc.NY, 160):
        l, h = max(y - 1, 0), min(y + 161, nc.NY)
        s = slice(l, h)
        blue = 0.85 * (b[s] / 12) + 0.29 * (m[s] / 15) + 0.04 * (r[s] / 34)
        z = corrected[2 * l : 2 * h, :-1].astype("f") * 1e5
        delta = cv.resize(blue, (2 * nc.NX, 2 * (h - l))) - z
        deficit = cv.resize(
            np.nan_to_num(delta), (nc.NX, h - l), interpolation=cv.INTER_AREA
        )
        v = np.stack(
            [b[s] - np.maximum(deficit, 0) * np.float32(12 / 0.85), m[s], r[s], p[s]],
            axis=2,
        )
        a[y : y + 160] = v[y - l : y - l + 160]
    a.flush()
    print("continuous sky fields ready", flush=True)


def transform(step):
    mat = cv.getRotationMatrix2D(((W - 1) / 2, (H - 1) / 2), -24, 1.0)
    mat[:, 2] += np.array([(CW - W) / 2 + 16, (CH - H) / 2])
    mat[1] *= -1
    mat[1, -1] += CH - 1
    mat[:, 2] = (
        mat[:, 2] + mat[:, :2] @ np.full(2, (step - 1) / 2) - (step - 1) / 2
    ) / step
    return mat


def star_transfer(planes):
    # Invert the tint weights for the scalar L, then desaturate the highlights.
    light = (planes[0] + 12 * planes[1]) / 13
    star = np.clip(np.arcsinh(light / 15) / 5, 0, 1)
    chroma = (1 - star**2) / np.maximum(light, 1.0e-6)
    return np.stack(
        [np.clip(star * (1 + (p - light) * chroma), 0, 1) for p in planes], axis=2
    )


def star_cache(t):
    stars = sf.load(t, "Stars_RGB")
    arr = np.lib.format.open_memmap(
        t / "stars.npy", "w+", dtype="uint16", shape=(H, W, 3)
    )
    for y in range(0, H, 256):
        part = stars[:, y : y + 256].astype("f") * 1e6
        s = star_transfer(np.nan_to_num(part))
        arr[y : y + 256] = np.uint16(s * 65535 + 0.5)
    arr.flush()
    print("v4 stars ready", flush=True)


def smooth(z):
    a = np.clip(z, 0, 1)
    return a * a * (3 - 2 * a)


def blur(a, sigma):
    return cv.GaussianBlur(a, (0, 0), sigma)


def visible(fields, step=1):
    b, m, r, p = fields.transpose(2, 0, 1)
    b = np.maximum((b - 4.6) / 12, 0)
    m = np.maximum((m - 3.4) / 15, 0)
    r = np.maximum((r - 5.5) / 34, 0)
    p = np.maximum((p - 1) / 40, 0)
    continuum = 0.44 * m + 0.56 * r
    reliable = smooth((continuum + 0.75 * p) / 0.52)
    b = b * (0.34 + 0.66 * reliable) + 0.24 * m * (1 - reliable)
    energy = 0.24 * b + 0.255 * m + 0.225 * r + 0.28 * p
    light = 0.029 + 0.96 * nc.tone(energy * 1.23)
    detail = 0.32 * (light - blur(light, max(0.54, 1.7 / step))) + 0.3 * (
        light - blur(light, 10 / step)
    )
    light = np.clip(
        light + detail + 0.105 * (light - blur(light, 25 / step)), 0.020, 0.985
    )
    # Relative excess separates the continuum, the transition and the outer knots.
    sigma = max(0.52, 2.6 / step)
    c = blur(continuum, sigma)
    ratio = blur(p, sigma) / (c + 0.16)
    blue = blur(b, sigma) / (c + 0.21)
    warm = smooth((ratio + 0.03 + 0.21 * (0.8 - blue)) / 0.76)
    high = smooth((ratio - 0.49) / 0.89)
    weights = np.stack([(1 - warm) * (1 - high), warm * (1 - high), high], axis=2)
    strength = (0.24 + 0.76 * smooth((c + 0.46 * p) / 0.83)) * smooth(
        (energy + 0.055) / 0.28
    )
    return light, weights, strength


PALETTES = {
    "D": [(0.59, 0.43, 0.99), (1.0, 0.51, 0.27), (0.22, 0.81, 1.0)],
    "E": [(0.17, 0.50, 1.0), (1.0, 0.69, 0.29), (1.0, 0.26, 0.45)],
    "F": [(1.0, 0.32, 0.28), (1.0, 0.66, 0.285), (0.10, 0.8, 0.78)],
}


def display(light, weights, strength, key):
    hues = np.float32(PALETTES[key])
    hues /= (hues @ np.float32([0.28, 0.53, 0.19]))[:, None]
    rgb = cv.transform(weights, hues.T)
    chroma = (rgb - 1) * (0.79 * strength[:, :, None])
    chroma += (1 - strength[:, :, None]) * np.float32([-0.155, -0.02, 0.285])
    # Smooth highlights without clipping a channel independently.
    scale = np.minimum(
        1.0, (1.0 - light) / np.maximum(light * np.max(chroma, axis=2), 1.0e-6)
    )
    return np.clip(light[:, :, None] * (1.0 + scale[:, :, None] * chroma), 0, 1)


def icc():
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def prints(t, out, *, sky_fn=visible, mix_fn=display, keys=PALETTES):
    import tifffile

    stars = cv.warpAffine(
        np.load(t / "stars.npy", mmap_mode="r"),
        transform(1),
        (CW, CH),
        flags=cv.INTER_CUBIC,
    )
    print("Native star grid", stars.shape, flush=True)
    raw = np.load(t / "fields.npy", mmap_mode="r")
    band = cv.warpAffine(
        raw,
        transform(2),
        (CW // 2, CH // 2),
        flags=cv.INTER_LINEAR,
        borderValue=(np.nan,) * 4,
    )
    print(
        "Sky grid",
        band.shape,
        "invalid",
        np.count_nonzero(~np.isfinite(band[:, :, 0])),
        flush=True,
    )
    assert np.isfinite(band).all()
    sky = sky_fn(band)
    del band
    print(
        "luminance percentiles",
        np.percentile(sky[0][::5, ::5], [0.01, 1, 25, 50, 90, 99.9, 100]),
        flush=True,
    )
    profile = icc()
    full = np.empty((CH, CW, 3), "uint16")
    for key in keys:
        preview = np.empty((CH // 4, CW // 4, 3), "uint8")
        for y in range(0, CH // 2, 128):
            start = max(y - 3, 0)
            end = min(y + 131, CH // 2)
            rgb = mix_fn(*(v[start:end] for v in sky), key)
            rgb = cv.resize(rgb, (CW, 2 * len(rgb)), interpolation=cv.INTER_LINEAR)[
                2 * (y - start) : 2 * (y - start) + 256
            ]
            s = stars[2 * y : 2 * y + len(rgb)].astype("f") / 65535
            rgb += (1 - rgb) * s
            full[2 * y : 2 * y + len(rgb)] = np.uint16(rgb * 65535 + 0.5)
            small = cv.resize(
                rgb**1.9, (CW // 4, len(rgb) // 4), interpolation=cv.INTER_AREA
            ) ** (1 / 1.9)
            preview[y // 2 : y // 2 + len(small)] = np.uint8(small * 255 + 0.5)
        stem = "N159_" + key
        Image.fromarray(preview).save(
            out / (stem + ".jpg"), quality=96, subsampling=0, icc_profile=profile
        )
        print("preview", key, flush=True)
        tifffile.imwrite(
            out / (stem + ".tif"),
            full,
            photometric="rgb",
            metadata=None,
            iccprofile=profile,
            description="N159 JWST 5114 | V4 stars | palette "
            + key
            + " | stretched display RGB",
        )
        print("TIFF", key, flush=True)


NAMES = {
    "D": "暮紫・銅橙・冰藍",
    "E": "深藍・琥珀金・玫瑰紅",
    "F": "珊瑚紅・暖金・青綠",
}


def sheets(out, palettes=PALETTES, names=NAMES):
    fontpath = Path("/mnt/c/Windows/Fonts/msjhbd.ttc")
    font = ImageFont.truetype(str(fontpath), 23)
    for name, w, h, bbox in [
        ("Compare", 594, 664, None),
        ("Rim", 594, 504, (740, 760, 1928, 1768)),
        ("Corner", 594, 504, (0, 1730, 1188, 2738)),
    ]:
        canvas = Image.new("RGB", (3 * w + 4 * 12, h + 90), "#0c111a")
        draw = ImageDraw.Draw(canvas)
        for i, key in enumerate(palettes):
            x = 12 + i * (w + 12)
            draw.text(
                (x + 3, 32),
                key + "    " + names[key],
                fill="#e6ebf2",
                font=font,
                anchor="lm",
            )
            for j, rgb in enumerate(palettes[key]):
                xx = x + w - 90 + j * 32
                draw.ellipse(
                    (xx, 23, xx + 18, 41), fill=tuple(round(ch * 255) for ch in rgb)
                )
            with Image.open(out / f"N159_{key}.jpg") as pic:
                part = pic.crop(bbox) if bbox is not None else pic
                canvas.paste(part.resize((w, h), Image.Resampling.LANCZOS), (x, 66))
        canvas.save(out / (name + ".jpg"), quality=97, subsampling=0, icc_profile=icc())


def browser(out, palettes=PALETTES, names=NAMES):
    import base64
    import json

    data = []
    for key, hues in palettes.items():
        photo = base64.b64encode((out / f"N159_{key}.jpg").read_bytes()).decode("ascii")
        colors = ["#" + "".join(f"{round(255 * c):02x}" for c in hue) for hue in hues]
        data.append(
            {
                "key": key,
                "name": names[key],
                "hues": colors,
                "src": "data:image/jpeg;base64," + photo,
            }
        )
    template = Path(__file__).with_name("n159_compare.html").read_text(encoding="utf8")
    (out / "N159_compare.html").write_text(
        template.replace("__PALETTES__", json.dumps(data, ensure_ascii=False)),
        encoding="utf8",
    )


if __name__ == "__main__":
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Proposal 5114 directory")
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--previews-only",
        action="store_true",
        help="Rebuild sheets and viewer from existing JPG files",
    )
    args = parser.parse_args()
    out = args.out or args.root / "20_N159_color"
    out.mkdir(parents=True, exist_ok=True)
    if not args.previews_only:
        cv.setNumThreads(6)
        with tempfile.TemporaryDirectory(prefix="n159_palettes_") as work:
            t = Path(work)
            prepare(args.root, t)
            star_cache(t)
            prints(t, out)
    sheets(out)
    browser(out)
