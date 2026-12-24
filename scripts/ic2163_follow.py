"""Recolor IC 2163 AF so infrared warmth follows infrared brightness.

One formula covers the whole frame. There is no spatial mask or feather. The
luminance of the saved AF trial is held fixed in linear light.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

from scripts.ic2163_depth import decode, f_coordinates, relight, smooth_color
from scripts.ic2163_grid import BANDS
from scripts.ic2163_junction import VIEW, digest, panel
from scripts.ic2163_palette import Y, blend, palette, ramp, repeat

MIR = BANDS[4:]
# Positions on the HR F ramp: faint dust, bright dust, and how far a high
# F1500W/F770W ratio moves bright dust back toward pale gold.
SETTINGS = {
    "S1": {"faint": 0.64, "bright": 0.79, "pale": 0.16, "chroma": 1.05},
    "S2": {"faint": 0.65, "bright": 0.85, "pale": 0.20, "chroma": 1.10},
}
SPAN = (0.6, 4.5)  # Infrared brightness relative to typical dust.
RATIO = (0.62, 1.05)  # F1500W / F770W, in MJy/sr per MJy/sr.


def step(t):
    a = np.clip(t, 0, 1)
    return a * a * (3 - 2 * a)


def rise(x, limits):
    lo, hi = np.log(limits)
    return (np.log(np.maximum(x, 1e-3)) - lo) / (hi - lo)


def brightness(bands, observed):
    """Mean of the three MIRI bands, each relative to its own typical dust level."""
    dust = observed & (bands["F770W"] > 3)
    ref = {k: float(np.median(bands[k][dust])) for k in MIR}
    return sum(np.maximum(bands[k], 0) / ref[k] for k in MIR) / 3, ref


def coordinates(maps, valid, bands, level, cfg, params):
    u, _, r, sat = maps.transpose(2, 0, 1)
    weight = (valid * np.minimum(1, 2 * sat)).astype("f4")

    def soft(z, sigma):
        return smooth_color(z.astype("f4"), weight, sigma)

    mix = params["settings"]
    ir = (mix["gain"] * r) ** mix["exponent"]
    w = ir / np.maximum((1 - r) ** mix["exponent"] + ir, 1e-7)
    # Smooth the noisy ratios. The infrared brightness keeps its resolution.
    w = 0.35 * w + 0.65 * soft(w, 2)
    u = 0.3 * u + 0.7 * soft(u, 3)
    num, den = (soft(np.maximum(bands[k], 0), 3.4) for k in ("F1500W", "F770W"))
    hot = np.clip(rise(num / np.maximum(den, 0.08), RATIO), 0, 1)
    glow = step(rise(level, SPAN))
    warm = cfg["faint"] + glow * (cfg["bright"] - cfg["faint"] - cfg["pale"] * hot)
    top = params["ramps"][5][2][1]
    t = top * u**1.48 * (1 - w) + warm * w
    sat = (0.25 * sat + 0.75 * soft(sat, 4.5)) * cfg["chroma"]
    return np.where(valid, np.clip(t, 0, 1), 0), np.where(valid, sat, 0)


def follow(t, level, observed, region):
    """Correlation of local color position with local infrared brightness."""
    weight = observed.astype("f4")

    def local(z):
        z = z.astype("f4")
        return smooth_color(z, weight, 2) - smooth_color(z, weight, 23)

    pair = local(t)[region], local(np.log(0.1 + level))[region]
    return float(np.corrcoef(*pair)[0, 1])


def load(root):
    inputs = {}

    def check(folder, name):
        rows = (root / folder / "SHA256SUMS").read_text().splitlines()
        want = {n: h for h, n in (s.split(maxsplit=1) for s in rows)}
        path = root / folder / name
        value = digest(path)
        if want[name] != value:
            raise ValueError(path)
        inputs[f"{folder}/{name}"] = value
        return path

    params = json.loads(check("09_color_hr_v4_02", "mix.json").read_text())
    with fits.open(check("09_color_hr_v4_02", "color_maps.fits")) as h:
        maps = np.nan_to_num(np.stack([a.data for a in h[1:5]], 2)).astype("f4")
        observed = h["FOOTPRINT"].data > 0
        valid = observed | (h["REPAIRED"].data > 0)
        header = h["IR_SHARE"].header.copy()
    with fits.open(check("09_color_hr_v4_02", "luminance.fits")) as h:
        light = np.nan_to_num(h[0].data.astype("f4"))
    with fits.open(check("08_color_v4_01", "analysis/analysis_display.fits")) as h:
        bands = {k: np.nan_to_num(h[k].data.astype("f4")) for k in BANDS}
    packed = cv2.imread(str(check("10_color_hr_v4_03", "F/AF_5040.tif")), -1)
    assert packed.dtype == np.uint16 and packed.shape == (2220, 5040, 3)
    return params, maps, observed, valid, header, light, bands, packed, inputs


def render(t, sat, colors, light, valid, target):
    small = (1 + (ramp(t, palette(colors)) - 1) * sat[..., None]) * valid[..., None]
    size = light.shape[::-1]
    norm = np.maximum(cv2.resize(valid.astype("f4"), size), 1e-6)[..., None]
    donor = blend(light, cv2.resize(small.astype("f4"), size) / norm)
    rgb = np.empty_like(donor)
    for i in range(0, len(light), 128):
        sl = slice(i, i + 128)
        rgb[sl] = relight(donor[sl], target[sl])
    rgb[~repeat(valid)] = 0
    return np.uint16(rgb[:, :, ::-1] * 65535 + 0.5)


def linear_y(packed):
    return decode(packed[:, :, ::-1].astype("f4") / 65535) @ Y


def shrink(packed):
    small = np.uint8(packed >> 8)
    return small, cv2.resize(small, (1680, 740), interpolation=cv2.INTER_AREA)


def run(root, dest):
    cv2.setNumThreads(2)
    params, maps, observed, valid, header, light, bands, packed, inputs = load(root)
    level, ref = brightness(bands, observed)
    target = linear_y(packed)
    target[~repeat(valid)] = 0
    dest.mkdir()
    dust = observed & (bands["F770W"] > 3)
    junction = np.zeros_like(observed)
    junction[400:530, 690:830] = observed[400:530, 690:830]
    old, _ = f_coordinates(maps, valid, params, "AF")
    report = {
        "inputs": inputs,
        "settings": SETTINGS,
        "span": SPAN,
        "ratio": RATIO,
        "typical_dust_MJy_sr": ref,
        "follow": {
            "AF03": {
                "junction": follow(old, level, observed, junction),
                "dust": follow(old, level, observed, dust),
            }
        },
        "max_abs_linear_Y_error": {},
    }
    before = shrink(packed)
    zoom = tuple(slice(s.start * 3, s.stop * 3) for s in VIEW)
    crops = [panel("AF   /   03", before[0][zoom], 660)]
    fulls = [before[1]]
    layers = [("IR_LEVEL", level), ("OLD_T", old)]
    for code, cfg in SETTINGS.items():
        t, sat = coordinates(maps, valid, bands, level, cfg, params)
        out = render(t, sat, params["ramps"][5][1], light, valid, target)
        path = dest / f"{code}_5040.tif"
        if not cv2.imwrite(str(path), out, [cv2.IMWRITE_TIFF_COMPRESSION, 1]):
            raise OSError(path)
        saved = cv2.imread(str(path), -1)
        np.testing.assert_array_equal(saved, out)
        error = float(np.abs(linear_y(saved) - target).max())
        assert error < 2e-5 and not saved[~repeat(valid)].any()
        report["max_abs_linear_Y_error"][code] = error
        report["follow"][code] = {
            "junction": follow(t, level, observed, junction),
            "dust": follow(t, level, observed, dust),
        }
        full, small = shrink(out)
        cv2.imwrite(str(dest / f"{code}_5040.png"), full)
        cv2.imwrite(str(dest / f"{code}.png"), small)
        crops.append(panel(f"{code}   /   05", full[zoom], 660))
        fulls.append(small)
        layers.append((f"{code}_T", t))
    view = np.where(observed, level, 0)[VIEW]
    gray = np.uint8(255 * np.clip(np.arcsinh(view * 2) / np.arcsinh(12), 0, 1))
    crops.append(panel("MIRI   7.7 + 11.3 + 15", gray, 660))
    cv2.imwrite(
        str(dest / "junction.png"),
        np.vstack([np.hstack(crops[:2]), np.hstack(crops[2:])]),
    )
    cv2.imwrite(str(dest / "compare.png"), np.vstack(fulls))
    hdus = [fits.PrimaryHDU()] + [
        fits.ImageHDU(np.where(valid, a, np.nan).astype("f4"), header, name=k)
        for k, a in layers
    ]
    fits.HDUList(hdus).writeto(dest / "follow.fits", checksum=True)
    (dest / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    (dest / "SHA256SUMS").write_text(
        "".join(f"{digest(p)}  {p.name}\n" for p in sorted(dest.iterdir()))
    )
    print(json.dumps(report["follow"], indent=1))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
