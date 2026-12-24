"""IC 2163 display palettes. Compute color coordinates on a matched PSF only."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image, ImageDraw, ImageFont

from scripts.ic2163_detail import GAINS, detail_map
from scripts.ic2163_views import bitmap

Y = np.array([0.2126, 0.7152, 0.0722], "f4")
KEYS = ("BLUE", "MID", "RED", "MIR_LOW", "MIR_HIGH")
# Independent short-to-long color ramps for optical and mid-infrared.
RAMPS = [
    (
        "紫藤與琥珀",
        "b293ff 5388ff 55dbe1 f3ddc1 ffce83",
        "8d53e2 f44266 ff623c ffb23c fff6c3",
    ),
    (
        "海藍與珊瑚",
        "7185fa 50bbf9 85dbc5 f6d8a1 ffb87d",
        "a665ef e94f86 f75e46 ff9a38 ffe671",
    ),
    (
        "靛紫與玫瑰",
        "a08eff 657feb 64c3f7 abe2dc ffd391",
        "734ceb d646aa ef4f79 ff8043 ffc679",
    ),
    (
        "冰藍與金焰",
        "8371ff 5284ff 43b3f7 99dacb ffe8b1",
        "c151ac ff6850 fda331 ffc76e fff7b2",
    ),
    (
        "薄荷與緋紅",
        "7062ed 349aef 73d6e6 a7ecd0 ffda8b",
        "fbdb64 f79754 f66362 e9387d b590ff",
    ),
    (
        "青玉與暮紫",
        "4887ff 8774ea c39bdf f1d5c6 fdc889",
        "2f9ee7 30c4bb 87d899 ff9a5b f43762",
    ),
    (
        "星藍與銅金",
        "767ef2 42a6ff 74e8ed bfceec f9e3ad",
        "f7b65d ff8c37 fb5947 e65193 a878ff",
    ),
    (
        "虹彩",
        "9371f1 3f81ee 48b4e6 82e7c3 f6e8a8",
        "70edd2 e0c660 fb7644 f52f75 a464fa",
    ),
]

# HR A samples a blackbody sequence at 40000, 15000, 9800, 7500, 5600,
# 3800, 2800 K. The remaining ramps are illustrative H-R diagram colors.
HR = [
    (
        "黑體參考",
        "9eb8ff b5c9ff cedaff ebecff ffefe4 ffcf9b ffb060",
        [0, 0.69, 0.59, 1],
    ),
    (
        "藍白淡金",
        "69a1ff 9cc4ff d7e9ff fff9ec ffe39e ffac5f f66b3d",
        [0, 0.63, 0.64, 1],
    ),
    (
        "七階星色",
        "307aff 83baff e1efff fff3cf ffda64 ff9536 ef3e25",
        [0, 0.65, 0.69, 1],
    ),
    (
        "深藍與熾紅",
        "155cf7 68a5ff b9dcff fff6e5 ffda76 ff7837 e9301d",
        [0, 0.60, 0.73, 1],
    ),
    (
        "暖白與赤金",
        "6993ff afcfff f2f6ff fff0bc ffcb69 f88b36 e5341a",
        [0.00, 0.65, 0.76, 1],
    ),
    (
        "淡藍與琥珀",
        "4680ff 79baff d5f0ff fff6df f8dd8b f59d48 f1592a",
        [0, 0.69, 0.98, 0.6],
    ),
    (
        "冰藍與橘紅",
        "4482ed 7ecaff cdeaff fff7ed ffe68b ff9a48 eb4022",
        [0, 0.53, 0.5, 1],
    ),
    (
        "恆星高對比",
        "3a65ff 64bcff dcefff fffbd9 ffe376 f68637 e44220",
        [0, 0.67, 0.80, 1],
    ),
]


def palette(colors):
    p = np.array([list(bytes.fromhex(k)) for k in colors.split()], dtype="f4")
    if not np.isfinite(p).all() or p.shape[1:] != (3,):
        raise ValueError("Expected RGB hex stops")
    p[p.max(1) == 0] = 1
    return p / (p @ Y)[:, None]


def coordinates(grid, d):
    with fits.open(d / "split5_display.fits") as h:
        c = np.stack([h[k].data for k in KEYS], 2).astype("f4")
        obs = h["FOOTPRINT"].data > 0
        fill = h["REPAIRED"].data > 0
        good = obs & np.isfinite(h["FR_BLUE"].data) & np.isfinite(h["FR_MIR_HIGH"].data)
        hdr = WCS(h["BLUE"].header).to_header()
    good &= fits.getdata(grid / "analysis.fits", "GAIA_ARC") > 2
    valid = obs | fill
    assert np.array_equal(np.isfinite(c).all(2), valid)
    c = np.nan_to_num(c)
    a = c[:, :, :3].sum(2)
    b = c[:, :, 3:].sum(2)
    ratio = a[good] / b[good]
    g0 = float(np.median(ratio))
    info = {
        "samples": int(good.sum()),
        "gain": g0,
        "gain_quartiles": np.percentile(ratio, [25, 50, 75]).tolist(),
    }
    flux = a + 0.068 * b

    # Smooth coefficients before division. Suppress hue noise in low signal.
    def denoise(c, strength):
        f = cv2.GaussianBlur(c, (0, 0), 0.8)
        g = cv2.GaussianBlur(c, (0, 0), 3.1)
        soft = 1 / (1 + strength**2)
        return f + (g - f) * soft[..., None]

    opt = denoise(c[:, :, :3], a / 1.3)
    mir = denoise(c[:, :, 3:], b / 10)
    h = opt.sum(2)
    m = mir.sum(2)

    def index(z, name):
        q = np.percentile(z[good], [4, 25, 50, 78, 97])
        info[name] = q.tolist()
        return np.interp(z, q, np.linspace(0, 1, 5)).astype("f4")

    u = index((opt[:, :, 2] - opt[:, :, 0]) / np.maximum(h, 1e-6), "hst_knots")
    v = index(mir[:, :, 1] / np.maximum(m, 1e-6), "mir_knots")
    r = g0 * m / np.maximum(h + g0 * m, 1e-6)
    sat = flux / (flux + 0.31)
    maps = np.stack([u, v, r, sat], axis=2)
    # Only color coordinates are smoothed. Use capped brightness to avoid
    # letting a bright knot color its entire neighborhood.
    weight = np.minimum(flux, 1.1)

    def blur(a):
        return cv2.GaussianBlur(a, (0, 0), 1.6)

    maps[:, :, :3] = blur(maps[:, :, :3] * weight[:, :, None]) / np.maximum(
        blur(weight)[:, :, None], 1e-7
    )
    maps = np.clip(maps, 0, 1)
    maps[~valid] = 0
    return maps, flux, obs, fill, hdr, info


def ramp(index, pal):
    n = len(pal) - 1
    t = np.clip(index * n, 0, n)
    i = np.minimum(t.astype(int), n - 1)
    return pal[i] + (pal[i + 1] - pal[i]) * (t - i.astype("f4"))[..., None]


def chroma(maps, opt, mir, gain=1, saturation=1, exponent=1.6):
    u, v, r, s = maps.transpose(2, 0, 1)
    a = (1 - r) ** exponent
    b = (gain * r) ** exponent
    w = b / np.maximum(a + b, 1e-7)
    if isinstance(mir, str):
        color = (
            ramp(u, palette(opt)) * (1 - w[..., None])
            + ramp(v, palette(mir)) * w[..., None]
        )
    else:
        # Mix positions on one stellar color sequence to avoid purple transitions.
        start, end, low, high = mir
        t = (start + (end - start) * u**1.48) * (1 - w) + (low + (high - low) * v) * w
        color = ramp(t, palette(opt))
    return 1 + (color - 1) * (s * saturation)[..., None]


def blend(light, col):
    delta = col - 1
    light = light[..., None]
    scale = np.minimum(
        light,
        np.minimum(
            (1 - light) / np.maximum(delta.max(2, keepdims=True), 1e-7),
            light / np.maximum(-delta.min(2, keepdims=True), 1e-7),
        ),
    )
    return np.clip(light + scale * delta, 0, 1)


def stretch(light):
    return np.tanh(np.arcsinh(np.maximum(light - 0.07, 0) * 1.32) / 3.82)


def luminance(grid, d, cache, flux, valid):
    # Local gain convention from the official-I2D preview, on the new PSFs.
    detail = detail_map(grid, d, cache)
    with fits.open(d / "analysis_display.fits") as h:
        proxy = sum(h[b].data * k for b, k in GAINS)

    def smooth(z):
        return cv2.GaussianBlur(np.where(valid, z, 0).astype("f4"), (0, 0), 2.0)

    gain = (smooth(flux) + 0.08) / (np.maximum(smooth(proxy), 0) + 0.08)
    norm = np.maximum(cv2.resize(valid.astype("f4"), (5040, 2220)), 1e-6)

    def up(z):
        return cv2.resize(np.where(valid, z, 0), (5040, 2220)) / norm

    broad = up(flux)
    w = broad / (broad + 0.105)
    light = stretch(w * detail * up(gain) + (1 - w) * broad)
    # Mild local contrast in compressed light. Limit the effect on star halos.
    for sigma, amount in [(5, 0.24), (19, 0.35)]:
        avg = cv2.GaussianBlur(light, (0, 0), sigma)
        light += amount * np.clip(light - avg, -0.048, 0.11) * light / (light + 0.08)
    light = np.clip(light, 0, 1)
    light[~repeat(valid)] = 0
    return light, norm


def repeat(mask):
    return np.repeat(np.repeat(mask, 3, axis=0), 3, axis=1)


def native_rgb(light, norm, maps, valid, pair, gain, saturation, exponent):
    small = chroma(maps, *pair, gain, saturation, exponent)
    full = (
        cv2.resize(np.where(valid[..., None], small, 0), (5040, 2220)) / norm[..., None]
    )
    out = np.empty_like(full)
    for i in range(0, len(light), 128):
        sl = slice(i, i + 128)
        out[sl] = blend(light[sl], full[sl])
    assert np.isfinite(out).all()
    assert np.max(abs(out @ Y - light)) < 1e-5
    return out


def board(items, columns, width, title, path):
    gap = 16
    height = round(width * 2220 / 5040)
    out = Image.new(
        "RGB",
        (
            gap + (width + gap) * columns,
            66 + (height + 56) * ((len(items) + columns - 1) // columns),
        ),
        "#0a101b",
    )
    draw = ImageDraw.Draw(out)

    def text(x, y, s, n, fill="#dbe9f8"):
        font = ImageFont.truetype("/mnt/c/Windows/Fonts/msjhbd.ttc", n)
        draw.text((x, y), s, font=font, fill=fill, anchor="lt")

    text(gap, 16, title, 25)
    for i, (name, pair, im) in enumerate(items):
        x = gap + (i % columns) * (width + gap)
        y = 62 + (i // columns) * (height + 56)
        text(x, y, name, 20, "#c1d6ed")
        for j, colors in enumerate(pair):
            if not isinstance(colors, str):
                continue
            for k, hexcode in enumerate(colors.split()):
                left = x + width - 240 + j * 125 + k * 23
                draw.rectangle((left, y + 4, left + 19, y + 16), fill="#" + hexcode)
        out.paste(im.resize((width, height), Image.Resampling.LANCZOS), (x, y + 33))
    out.save(path)


def save_lab(out, maps, light, info):
    import base64

    small = cv2.resize(light, (1680, 740), interpolation=cv2.INTER_AREA)
    pack = np.concatenate([maps, small[..., None]], axis=2)
    raw = base64.b64encode(
        np.uint8(np.clip(pack * 255 + 0.5, 0, 255)).tobytes()
    ).decode()
    template = Path(__file__).with_suffix(".html").read_text()
    page = template.replace(
        "__SETTINGS__", json.dumps(info, ensure_ascii=False)
    ).replace("__PLANES__", raw)
    (out / "mix.html").write_text(page)


def run(grid, d, out, cache=None, *, hr=False):
    cv2.setNumThreads(2)
    out.mkdir()
    maps, flux, obs, fill, hdr, info = coordinates(grid, d)
    valid = obs | fill
    light, norm = luminance(grid, d, cache, flux, valid)
    settings = {"gain": 0.82, "saturation": 0.94, "exponent": 1.38}
    ramps = HR if hr else RAMPS
    if hr:
        settings = {"gain": 0.65, "saturation": 1.0, "exponent": 1.83}
    default = "D" if hr else "F"
    info.update(
        ramps=ramps, settings=settings, default=default, native_gain=GAINS, hr=hr
    )
    info["ratios"] = [0.35, 0.65, 1.15] if hr else [0.41, 0.82, 1.64]
    layers = [fits.PrimaryHDU()]
    for i, key in enumerate(["OPT_INDEX", "MIR_INDEX", "IR_SHARE", "SAT"]):
        layers.append(
            fits.ImageHDU(np.where(valid, maps[:, :, i], np.nan), hdr, name=key)
        )
    layers.append(fits.ImageHDU(obs.astype("u1"), hdr, name="FOOTPRINT"))
    layers.append(fits.ImageHDU(fill.astype("u1"), hdr, name="REPAIRED"))
    fits.HDUList(layers).writeto(out / "color_maps.fits", checksum=True)
    hdr = WCS(fits.getheader(d / "F555W.fits", "SCI")).to_header()
    hdr["BUNIT"] = "1"
    hdr.add_history("Display luminance. Masks use 3x repeated analysis support.")
    fits.HDUList(
        [
            fits.PrimaryHDU(np.where(repeat(valid), light, np.nan), hdr),
            fits.ImageHDU(repeat(obs).astype("u1"), hdr, name="FOOTPRINT"),
            fits.ImageHDU(repeat(fill).astype("u1"), hdr, name="REPAIRED"),
        ]
    ).writeto(out / "luminance.fits", checksum=True)
    tiles = []
    ratios = []
    detail = []
    info["hue_bins_30deg"] = {}
    for i, (name, *pair) in enumerate(ramps):
        code = chr(65 + i)
        print(code, name, flush=True)
        rgb = native_rgb(light, norm, maps, valid, pair, **settings)
        tiff = out / f"{code}_5040.tif"
        packed = np.uint16(rgb[:, :, ::-1] * 65535 + 0.5)
        if not cv2.imwrite(str(tiff), packed, [cv2.IMWRITE_TIFF_COMPRESSION, 1]):
            raise OSError(tiff)
        np.testing.assert_equal(cv2.imread(str(tiff), cv2.IMREAD_UNCHANGED), packed)
        im = Image.fromarray(np.uint8(packed[:, :, ::-1] >> 8))
        im.save(out / f"{code}_5040.png", compress_level=2)
        preview = im.resize((1680, 740), Image.Resampling.LANCZOS)
        tiles.append((code + "    " + name, pair, preview))
        preview.save(out / f"{code}.png")
        detail.append((code + "    " + name, pair, im.crop((1640, 944, 3240, 1649))))
        # Count well-lit, visibly colored pixels at identical locations and sampling.
        hsv = cv2.cvtColor(np.asarray(preview), cv2.COLOR_RGB2HSV)
        strong = obs & (hsv[:, :, 2] >= 55) & (hsv[:, :, 1] >= 55)
        counts = np.bincount(hsv[:, :, 0][strong] // 15, minlength=12)
        info["hue_bins_30deg"][code] = counts.tolist()
        if code == default:
            for g in info["ratios"]:
                cur = settings | {"gain": g}
                alt = (
                    preview
                    if g == settings["gain"]
                    else bitmap(
                        native_rgb(light, norm, maps, valid, pair, **cur)
                    ).resize((1680, 740), Image.Resampling.LANCZOS)
                )
                ratios.append(
                    (
                        f"{code}    MIRI   × {g:.2f}    /    增益  {g * info['gain']:.3f}",
                        pair,
                        alt,
                    )
                )
    desc = (
        "赫羅圖配色    ·    藍、藍白、白、黃白、黃、橙、紅    /    固定亮度與紅外線增益"
        if hr
        else "七波段試色    ·    固定亮度與紅外線增益    ·    左五色 HST，右五色 MIRI"
    )
    board(tiles, 2, 778, "IC 2163 + NGC 2207     /     " + desc, out / "palettes.png")
    board(
        detail,
        2,
        778,
        "IC 2163 + NGC 2207     /     兩星系之間的旋臂     ·     同區域、同亮度",
        out / "arms.png",
    )
    board(
        ratios,
        1,
        1050,
        default
        + "    "
        + ramps[ord(default) - 65][0]
        + "    /    固定色盤與亮度，改變 MIRI 對色彩的貢獻",
        out / "gain.png",
    )
    (out / "mix.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False)
    )
    save_lab(out, maps, light, info)


def replay(folder, config, out):
    cv2.setNumThreads(2)
    cfg = json.loads(config.read_text())
    pair = cfg.pop("opt"), cfg.pop("mir")
    with fits.open(folder / "color_maps.fits") as h:
        maps = np.nan_to_num(np.stack([k.data for k in h[1:5]], 2))
        valid = (h["FOOTPRINT"].data > 0) | (h["REPAIRED"].data > 0)
    light = np.nan_to_num(fits.getdata(folder / "luminance.fits").astype("f4"))
    norm = np.maximum(cv2.resize(valid.astype("f4"), (5040, 2220)), 1e-6)
    rgb = native_rgb(light, norm, maps, valid, pair, **cfg)
    if out.suffix.lower() not in {".tif", ".tiff"} or out.exists():
        raise ValueError("Choose a new TIFF path")
    if not cv2.imwrite(
        str(out),
        np.uint16(rgb[:, :, ::-1] * 65535 + 0.5),
        [cv2.IMWRITE_TIFF_COMPRESSION, 1],
    ):
        raise OSError(out)


if __name__ == "__main__":
    if sys.argv[1] == "replay":
        replay(*map(Path, sys.argv[2:]))
    else:
        hr = sys.argv[1] == "--hr"
        run(*map(Path, sys.argv[2 if hr else 1 :]), hr=hr)
