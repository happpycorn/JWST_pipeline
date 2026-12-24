"""Display-only IC 2163 junction trial from the registered V4 and HR archives."""

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from scripts.ic2163_depth import decode, encode, f_coordinates, relight, smooth_color
from scripts.ic2163_grid import BANDS
from scripts.ic2163_palette import Y, blend, palette, ramp, repeat

# The work box includes a margin outside the spatial taper for interpolation.
BOX = np.s_[330:620, 580:1000]
NATIVE = np.s_[990:1860, 1740:3000]
VIEW = np.s_[362:572, 635:965]
ZOOM = np.s_[1086:1716, 1905:2895]


def step(t):
    a = np.clip(t, 0, 1)
    return a * a * (3 - 2 * a)


def feather(shape):
    y, x = np.ogrid[: shape[0], : shape[1]]
    return (
        step((x - 600) / 95)
        * step((985 - x) / 95)
        * step((y - 340) / 59)
        * step((607 - y) / 72)
    ).astype("f4")


def detail(band, observed):
    weight = (observed & np.isfinite(band)).astype("f4")
    level = smooth_color(np.where(weight > 0, band, 0), weight, 2.4)
    # Soft floor in MJy/sr for the display transform only.
    log = np.log(0.45 + np.maximum(level, 0))
    return log - smooth_color(log, weight, 23)


def correction(t, sat, bands, observed):
    q = np.median([detail(bands[k], observed) for k in BANDS[4:]], axis=0)
    weight = observed * np.minimum(1, 2 * sat)
    broad = smooth_color(t, weight, 18)
    warm = step((smooth_color(t, weight, 10) - 0.48) / 0.19)
    goal = 0.635 + 0.045 * np.tanh((broad - 0.65) / 0.10) + 0.115 * np.tanh(q / 0.46)
    delta = 0.90 * warm * (goal - t)
    return q, delta


def panel(title, im, width):
    size = (width, round(width * 210 / 330))
    pic = cv2.resize(
        im,
        size,
        interpolation=cv2.INTER_AREA if width < im.shape[1] else cv2.INTER_LINEAR,
    )
    if pic.ndim == 2:
        pic = cv2.cvtColor(pic, cv2.COLOR_GRAY2BGR)
    out = cv2.copyMakeBorder(pic, 36, 0, 3, 3, cv2.BORDER_CONSTANT, value=(23, 19, 16))
    cv2.putText(
        out,
        title,
        (12, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.59,
        (233, 226, 218),
        1,
        cv2.LINE_AA,
    )
    return out


def sources(bands, observed):
    for key, a in bands.items():
        z = a[VIEW]
        ok = observed[VIEW] & np.isfinite(z)
        scaled = np.arcsinh(z * 3 / np.median(z[ok]))
        lo, hi = np.percentile(scaled[ok], [0.5, 99.5])
        yield (
            key,
            np.uint8(255 * np.where(ok, np.clip((scaled - lo) / (hi - lo), 0, 1), 0)),
        )


def render(src, dest, code, donor, alpha):
    path = dest / f"{code}_5040.tif"
    packed = cv2.imread(str(src), -1)
    assert packed.dtype == np.uint16 and packed.shape == (2220, 5040, 3)
    rgb = packed[NATIVE][:, :, ::-1].astype("f4") / 65535
    lin = decode(rgb)
    y = lin @ Y
    candidate = decode(relight(donor, y))
    mixed = encode(lin + alpha[..., None] * (candidate - lin))
    result = packed.copy()
    use = alpha > 0
    result[NATIVE][use] = np.rint(65535 * np.clip(mixed[use, ::-1], 0, 1)).astype("u2")
    if not cv2.imwrite(str(path), result, [cv2.IMWRITE_TIFF_COMPRESSION, 1]):
        raise OSError(path)
    saved = cv2.imread(str(path), -1)
    np.testing.assert_array_equal(saved, result)
    changed = np.any(saved != packed, axis=2)
    outside = changed.copy()
    outside[NATIVE][use] = False
    assert not outside.any()
    error = np.abs(decode(saved[NATIVE][:, :, ::-1].astype("f4") / 65535) @ Y - y)
    assert error.max() < 2e-5
    small = np.uint8(saved >> 8)
    cv2.imwrite(str(dest / f"{code}_5040.png"), small)
    cv2.imwrite(
        str(dest / f"{code}.png"),
        cv2.resize(small, (1680, 740), interpolation=cv2.INTER_AREA),
    )
    old = np.uint8(packed[ZOOM] >> 8)
    new = small[ZOOM]
    gray = np.uint8(
        np.clip(
            encode(decode(packed[ZOOM][:, :, ::-1].astype("f4") / 65535) @ Y) * 255,
            0,
            255,
        )
    )
    cv2.imwrite(
        str(dest / f"{code}_compare.png"),
        np.hstack(
            [panel(code + "   /   03", old, 693), panel(code + "   /   04", new, 693)]
        ),
    )
    return {
        "max_abs_linear_Y_error": float(error.max()),
        "changed": int(changed.sum()),
        "outside": int(outside.sum()),
    }, [(code + "   /   03", old), (code + "   /   04", new), (code + "   /   Y", gray)]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(root, dest):
    cv2.setNumThreads(2)
    inputs = {}

    def check(folder, name):
        src = root / folder
        hashes = {
            n: h
            for h, n in (
                s.split(maxsplit=1)
                for s in (src / "SHA256SUMS").read_text().splitlines()
            )
        }
        path = src / name
        value = digest(path)
        if hashes[name] != value:
            raise ValueError(path)
        inputs[str(path.relative_to(root))] = value
        return path

    def hr(name):
        return check("09_color_hr_v4_02", name)

    params = json.loads(hr("mix.json").read_text())
    with fits.open(hr("color_maps.fits")) as h:
        maps = np.nan_to_num(np.stack([a.data for a in h[1:5]], 2))
        observed = h["FOOTPRINT"].data > 0
        repaired = h["REPAIRED"].data > 0
    valid = observed | repaired
    with fits.open(check("08_color_v4_01", "analysis/analysis.fits")) as h:
        np.testing.assert_equal(observed, h["FOOTPRINT"].data > 0)
        header = WCS(h[BANDS[0]].header).to_header()
        bands = {k: h[k].data.astype("f4") for k in BANDS}
    with fits.open(hr("luminance.fits")) as h:
        np.testing.assert_equal(h["FOOTPRINT"].data, repeat(observed))
        light = np.nan_to_num(h[0].data[NATIVE].astype("f4"))
    t, sat = f_coordinates(maps, valid, params, "AF")
    q, delta = correction(t, maps[..., 3], bands, observed)
    mask = feather(t.shape) * observed
    size = light.shape[::-1]
    alpha = cv2.resize(mask[BOX], size) * repeat(observed[BOX])
    col = (
        1
        + (ramp((t + delta)[BOX], palette(params["ramps"][5][1])) - 1)
        * sat[BOX][..., None]
    )
    norm = cv2.resize(valid[BOX].astype("f4"), size)
    donor = blend(
        light,
        cv2.resize(col * valid[BOX][..., None], size)
        / np.maximum(norm[..., None], 1e-6),
    )
    dest.mkdir()
    report = {"inputs": inputs, "trace": []}
    for code in ("AF", "F2"):
        src = check("10_color_hr_v4_03", f"F/{code}_5040.tif")
        report[code], tiles = render(src, dest, code, donor, alpha)
        if code == "AF":
            tiles += list(sources(bands, observed))
            panels = [panel(k, v, 495) for k, v in tiles]
            cv2.imwrite(
                str(dest / "bands.png"),
                np.vstack([np.hstack(panels[i : i + 2]) for i in range(0, 10, 2)]),
            )
    layers = {
        "FOOTPRINT": observed.astype("u1"),
        "REPAIRED": repaired.astype("u1"),
        "FEATHER": mask,
        "IR_DETAIL": q,
        "OLD_T": t,
        "DONOR_T": t + delta,
    }
    hdus = [fits.PrimaryHDU()]
    for key, value in layers.items():
        if key in ("IR_DETAIL", "OLD_T", "DONOR_T"):
            value = np.where(observed, value, np.nan)
        hdus.append(fits.ImageHDU(value, header=header, name=key))
    fits.HDUList(hdus).writeto(dest / "junction.fits", checksum=True)
    for y in (424, 454):
        p = (y, 775)
        row = {
            k: float(
                smooth_color(np.where(observed, a, 0), observed.astype("f4"), 2)[p]
            )
            for k, a in bands.items()
        }
        report["trace"].append(
            {
                "x": 775,
                "y": y,
                "old": float(t[p]),
                "donor": float((t + delta)[p]),
                "sigma2_MJy_sr": row,
            }
        )
    (dest / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    (dest / "SHA256SUMS").write_text(
        "".join(f"{digest(p)}  {p.name}\n" for p in sorted(dest.iterdir()))
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
