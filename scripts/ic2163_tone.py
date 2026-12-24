"""Turn the linear luminance (STAR + DUST) into the display luminance.

Order follows N159: GHS, broad highlight compression, local histogram, dark clouds,
fine detail. Steps after GHS work on display values (sRGB encoded, 0 to 1). All
lengths are in full-resolution pixels and `scale` is the size of a working pixel.
Bright compact sources are taken out first and screened back at the end, so they
cannot pull on their surroundings.
"""

import argparse
import copy
import json
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

# Nuclei are compact and bright but belong to the galaxies: x, y, radius.
NUCLEI = [[3190, 1280, 90], [1635, 1890, 60]]

BASE = {
    "split": {"core": 2.0, "ring": 9.0, "ratio": 1.6, "least": 1.2, "grow": 7.0, "nuclei": NUCLEI},
    "balance": {
        "knee": 4.0,
        "power": 0.34,
        "smooth": 8.0,
        "reveal": 0.65,
        "width": 24.0,
        "deepen": 0.4,
        "dim": 0.0,
    },
    "ghs": {"b": -0.725, "slope": 4.14, "sym": 0.088, "black": 0.0, "white": 50.0},
    "hdr": {"levels": [6, 7], "knee": 0.66, "soft": 0.05, "amount": 0.16},
    "lhe": {"radius": 300.0, "limit": 1.8, "blend": 0.12, "dark": 0.20, "bins": 128},
    "clouds": {
        "radii": [12, 36, 90, 170],
        "weights": [0.35, 0.6, 0.5, 0.5],
        "limit": 0.09,
        "gain": 1.0,
        "clear": 14.0,
        "dark": 0.12,
        "star": 0.7,
    },
    "detail": {"gains": [0.1, 0.35, 0.35, 0.2], "limit": 0.065, "noise": 0.012, "dark": 0.20},
    "finish": {
        "contrast": 0.5,
        "pivot": 0.38,
        "toe": 0.6,
        "ease": 0.025,
        "gamma": 0.97,
        "top": 0.985,
    },
}

STRENGTHS = {
    "mild": {
        "balance": {"reveal": 0.4, "deepen": 0.25},
        "lhe": {"blend": 0.08},
        "clouds": {"gain": 0.6, "limit": 0.08},
        "detail": {"gains": [0.05, 0.2, 0.2, 0.12]},
        "finish": {"contrast": 0.3, "gamma": 0.975},
    },
    "medium": {},
    "strong": {
        "balance": {"reveal": 0.9, "deepen": 0.7},
        "lhe": {"blend": 0.18},
        "clouds": {"gain": 1.4, "limit": 0.13},
        "detail": {"gains": [0.12, 0.5, 0.5, 0.3]},
        "finish": {"contrast": 0.7, "gamma": 0.955},
    },
}


def settings(name="medium", **changes):
    """Parameters of one strength. Extra keyword groups override single values."""
    p = copy.deepcopy(BASE)
    for source in (STRENGTHS[name], changes):
        for group, values in source.items():
            unknown = set(values) - set(p[group])
            if unknown:
                raise KeyError(f"{group}: {sorted(unknown)}")
            p[group].update(copy.deepcopy(values))
    return p


def blur(a, sigma):
    """Gaussian blur. Wide kernels run on a reduced image."""
    n = 1 if sigma <= 6 else 2 ** int(np.log2(sigma / 3))
    if n == 1:
        return cv2.GaussianBlur(a, (0, 0), max(sigma, 0.05), borderType=cv2.BORDER_REFLECT_101)
    h, w = a.shape
    pad = cv2.copyMakeBorder(a, 0, -h % n, 0, -w % n, cv2.BORDER_REFLECT_101)
    small = cv2.resize(pad, None, fx=1 / n, fy=1 / n, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / n, borderType=cv2.BORDER_REFLECT_101)
    return cv2.resize(small, pad.shape[::-1], interpolation=cv2.INTER_CUBIC)[:h, :w]


def spline(levels):
    """Gaussian width equal to that many passes of the B3 wavelet smoothing."""
    return float(np.sqrt((4.0**levels - 1) / 3))


def linear(v):
    """Undo the sRGB curve. `paint` in ic2163_wallpaper expects this linear luminance."""
    return np.where(v <= 0.04045, v / 12.92, ((np.maximum(v, 0) + 0.055) / 1.055) ** 2.4).astype("f4")


def srgb(z):
    z = np.asarray(z, "f4")
    return np.where(
        z <= 0.0031308, 12.92 * z, 1.055 * np.maximum(z, 1e-9) ** (1 / 2.4) - 0.055
    ).astype("f4")


def split(y, p, scale=1.0):
    """Separate compact bright sources. Returns the soft mask and the filled image."""
    s = 1 / scale
    ring = blur(y, p["ring"] * s)
    hot = (blur(y, p["core"] * s) > p["ratio"] * ring) & (y > p["least"])
    n = 2 * int(np.ceil(p["grow"] * s)) + 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    hot = cv2.dilate(hot.astype("u1"), disk).astype("f4")
    for x, row, r in p["nuclei"]:
        cv2.circle(hot, (round(x * s), round(row * s)), round(r * s), 0.0, -1)
    keep = 1 - hot
    fill, width = np.zeros_like(y), p["ring"] * s
    seen = np.zeros_like(y)
    for k in (1, 2, 4, 8, 16):
        mass = blur(keep, k * width)
        value = blur(y * keep, k * width) / np.maximum(mass, 1e-3)
        use = (1 - seen) * np.clip(mass / 0.25, 0, 1)
        fill += use * value
        seen += use
    fill = np.where(seen > 1e-3, fill / np.maximum(seen, 1e-3), y)
    mask = np.clip(blur(hot, 1.5 * s), 0, 1)
    return mask, np.minimum(y, y + mask * (fill - y))


def troughs(a, radii, weights, scale=1.0):
    """Depth of places darker than both sides, so the edge of an arm gives nothing."""
    h, w = a.shape
    field = np.zeros_like(a)
    for radius, weight in zip(radii, weights):
        r = radius / scale
        n = 1 if r < 12 else 2 ** int(np.log2(r / 6))
        small = a if n == 1 else cv2.resize(a, (w // n, h // n), interpolation=cv2.INTER_AREA)
        r /= n
        small = blur(small, 0.21 * r)
        m = int(np.ceil(r)) + 1
        p = cv2.copyMakeBorder(small, m, m, m, m, cv2.BORDER_REFLECT_101)
        total = 0.0
        for angle in np.arange(6) * np.pi / 6:
            u, v = round(r * np.cos(angle)), round(r * np.sin(angle))
            H, W = small.shape
            left = p[m - v : m - v + H, m - u : m - u + W]
            right = p[m + v : m + v + H, m + u : m + u + W]
            x = 0.5 * (left + right - np.hypot(left - right, 0.0025)) - small
            total = total + 0.5 * (x + np.hypot(x, 0.0015)) - 0.0003
        depth = np.maximum(total / 6, 0).astype("f4")
        field += weight * (depth if n == 1 else cv2.resize(depth, (w, h), interpolation=cv2.INTER_CUBIC))
    return np.maximum(field, 0)


def ghs(z, p):
    """Generalized hyperbolic stretch. z is luminance above sky over REF."""

    def f(x):
        r = x - p["sym"]
        power = (1 + 1 / p["b"]) * np.log1p(-p["b"] * p["slope"] * np.abs(r))
        return -np.sign(r) * np.expm1(power)

    low, high = f(np.float64(p["black"])), f(np.float64(p["white"]))
    return ((f(z) - low) / (high - low)).astype("f4")


def balance(star, dust, p, lane, scale=1.0):
    """Ease bright starlight toward the dust, and optionally let lanes deepen it.

    `reveal` shows the dust filaments that a bulge outshines, as a signed contrast
    around their own local mean, so the bulge keeps its brightness.
    """
    level = np.maximum(blur(star, p["smooth"] / scale), 0) / p["knee"]
    if p["reveal"]:
        near = blur(dust, 1.2 / scale)
        wide = blur(near, p["width"] / scale)
        contrast = np.tanh((near - wide) / np.maximum(wide, 0.02))
        star = star * (1 + p["reveal"] * contrast * level**2 / (1 + level**2))
        del near, wide, contrast
    star = star * (1 + level**2) ** (-p["power"] / 2)
    if lane is not None:
        cut = np.tanh(lane / 0.1)
        star = star * np.exp(-p["deepen"] * cut)
        dust = dust * (1 - p["dim"] * cut)
    return star, dust


def hdr(v, p, scale=1.0):
    """Bend only the broad light above the knee. Structure below that size stays."""
    out = v.copy()
    for level in p["levels"]:
        b = blur(v, spline(level) / scale)
        bend = p["soft"] * np.logaddexp(0, (b - p["knee"]) / p["soft"])
        # Weight by the pixel itself, so darker places beside a nucleus are not pulled down.
        here = np.clip((v - 0.75 * p["knee"]) / (0.25 * p["knee"]), 0, 1)
        out -= p["amount"] / len(p["levels"]) * bend * here * here * (3 - 2 * here)
    return out.astype("f4")


def lhe(v, p, scale=1.0):
    """Clipped local histogram in a smooth round window, without tiles."""
    h, w = v.shape
    bins = p["bins"]
    cell = max(int(p["radius"] / scale / 12), 1)
    gh, gw = -(-h // cell), -(-w // cell)
    k = np.minimum((np.clip(v, 0, 1) * bins).astype("i4"), bins - 1)
    row = (np.arange(h) // cell)[:, None] * gw + np.arange(w)[None] // cell
    count = np.bincount((row * bins + k).ravel(), minlength=gh * gw * bins)
    cube = count.reshape(gh, gw, bins).astype("f4")
    del k, row, count
    # A disk of this radius has the same spread as a Gaussian of half the radius.
    sigma = 0.5 * p["radius"] / scale / cell
    for i in range(bins):
        cube[..., i] = cv2.GaussianBlur(cube[..., i], (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)
    cube /= cube.sum(2, keepdims=True)
    cube = np.minimum(cube, p["limit"] / bins)
    cube += (1 - cube.sum(2, keepdims=True)) / bins
    edges = np.concatenate([np.zeros((gh, gw, 1), "f4"), np.cumsum(cube, 2)], 2)
    out = np.empty_like(v)
    gx = (np.arange(w, dtype="f4") + 0.5) / cell - 0.5
    x = np.broadcast_to(gx, (256, w))
    for j in range(0, h, 256):
        part = np.clip(v[j : j + 256], 0, 1) * bins
        n = len(part)
        gy = (np.arange(j, j + n, dtype="f4") + 0.5) / cell - 0.5
        y = np.clip(gy, 0, gh - 1)
        y0 = np.minimum(y.astype(int), max(gh - 2, 0))
        t = (y - y0)[:, None]
        xx = np.clip(x[:n], 0, gw - 1)
        x0 = np.minimum(xx.astype(int), max(gw - 2, 0))
        u = xx - x0
        b0 = np.minimum(part.astype(int), bins - 1)
        g = part - b0
        total = 0
        for dy, wy in ((0, 1 - t), (1, t)):
            for dx, wx in ((0, 1 - u), (1, u)):
                a = np.minimum(y0[:, None] + dy, gh - 1), np.minimum(x0 + dx, gw - 1)
                total = total + wy * wx * ((1 - g) * edges[a[0], a[1], b0] + g * edges[a[0], a[1], b0 + 1])
        out[j : j + n] = total
    change = out - v
    change -= blur(change, p["radius"] / scale)  # keep the broad layering
    return v + p["blend"] * change * guard(v, p["dark"], scale)


def guard(v, dark, scale=1.0):
    """Close to 0 on the sky and 1 on the galaxies."""
    b = np.maximum(blur(v, 6 / scale), 0) ** 2
    return b / (b + dark**2)


def clouds(v, vstar, p, scale=1.0, far=1.0):
    """Darken troughs. `star` sets how much of the depth is read from starlight alone."""
    depth = np.zeros_like(v)
    for part, share in ((vstar, p["star"]), (v, 1 - p["star"])):
        if share:
            depth += share * troughs(part, p["radii"], p["weights"], scale)
    cut = far * p["limit"] * np.tanh(p["gain"] * depth / p["limit"])
    return v - cut * guard(v, p["dark"], scale)


def fine(v, p, scale=1.0):
    """Lift wavelet planes of 2, 4, 8 and 16 pixels where they stand above noise."""
    out, last, before = v.copy(), blur(v, spline(1) / scale), spline(1)
    for j, gain in enumerate(p["gains"]):
        width = spline(j + 2)
        smooth = blur(last, np.sqrt(width**2 - before**2) / scale)
        q = last - smooth
        power = blur(q * q, 1.6 * 2 ** (j + 1) / scale)
        trust = power / (power + p["noise"] ** 2)
        out += gain * p["limit"] * np.tanh(q / p["limit"]) * trust * guard(v, p["dark"], scale)
        last, before = smooth, width
    return out


def finish(v, p):
    """Gentle S-curve around the disk level, quiet sky and soft shoulder, then brightness."""
    v = v + p["contrast"] * np.clip(v, 0, 1) * np.clip(1 - v, 0, 1) * (v - p["pivot"])
    v = np.where(v < 0.004, 0.004 * np.exp(np.minimum(v - 0.004, 0) / 0.004), v)
    v = v * (1 - p["toe"] * np.exp(-v / p["ease"]))
    k = 0.90
    room = p["top"] - k
    v = np.where(v > k, k + room * np.tanh((v - k) / room), v)
    return (np.maximum(v, 0) ** p["gamma"]).astype("f4")


def chain(star, dust, sky, ref, params, stars=None, scale=1.0, keep=None):
    """Display luminance (sRGB encoded) from linear planes.

    With `stars`, star and dust must be starless and `stars` is the linear light to
    screen back. Without it a simple internal split is used. `keep` may be a dict
    that receives the image after every step.
    """
    p = params
    star, dust = (np.maximum(np.nan_to_num(a), 0).astype("f4") / ref for a in (star, dust))
    if stars is None:
        whole = star + dust
        _, rest = split(whole, p["split"], scale)
        share = rest / np.maximum(whole, 1e-6)
        stars = whole - rest
        star, dust = star * share, dust * share
        del whole, rest, share
    else:
        stars = np.maximum(np.nan_to_num(stars), 0).astype("f4") / ref
    base = sky / ref

    def view(a):
        return np.maximum(ghs(np.maximum(a - base, 0), p["ghs"]), 0)

    first = view(star + dust)
    # Sources pass the same point curves, so they keep their step above the background.
    low = finish(first, p["finish"])
    glow = finish(view(star + dust + stars), p["finish"]) - low
    glow = np.clip(glow / np.maximum(1 - low, 0.02), 0, 1)
    del stars, low

    def note(name, v):
        if keep is not None:
            keep[name] = 1 - (1 - np.clip(v, 0, 1)) * (1 - glow)

    note("ghs", first)
    c = p["clouds"]
    # Bright stars leave small rings in the layers. Those are not dust.
    far = 1 - np.clip(4 * blur(np.clip((glow - 0.5) / 0.2, 0, 1), c["clear"] / scale), 0, 1)
    lane = None
    if p["balance"]["deepen"] or p["balance"]["dim"]:
        lane = troughs(view(star), c["radii"], c["weights"], scale)
        lane *= far * guard(first, c["dark"], scale)
    star, dust = balance(star, dust, p["balance"], lane, scale)
    v = view(star + dust)
    note("balance", v)
    vstar = view(star)
    del star, dust, lane, first
    for name, step in (("hdr", hdr), ("lhe", lhe)):
        v = step(v, p[name], scale)
        note(name, v)
    v = clouds(v, vstar, c, scale, far)
    note("clouds", v)
    v = fine(v, p["detail"], scale)
    note("detail", v)
    v = finish(v, p["finish"])
    v = 1 - (1 - v) * (1 - glow)
    if keep is not None:
        keep["finish"] = v
    return v.astype("f4")


def label(a, text):
    a = np.ascontiguousarray(a)
    cv2.putText(a, text, (9, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(a, text, (9, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return a


def picture(v):
    return np.dstack([np.uint8(255 * np.clip(v, 0, 1) + 0.5)] * 3)


PLACES = {"NGC2207": (2890, 1030), "IC2163": (1390, 1650), "gap": (2350, 1800)}


def main(source, dest, strengths, stars, half):
    cv2.setNumThreads(3)
    (dest / "QA").mkdir(parents=True, exist_ok=True)
    with fits.open(source) as h:
        head = h[0].header
        sky, ref, top = (float(head[k]) for k in ("SKY", "REF", "TOP"))
        planes = {k: h[k].data.astype("f4") for k in ("STAR", "DUST")}
        extra = h["STARS"].data.astype("f4") if "STARS" in h else None
        frame = h["STAR"].header.copy()
    if stars:
        with fits.open(stars) as h:
            extra = next(x.data for x in h if x.data is not None).astype("f4")
    scale = 1.0
    if half:
        shape = planes["STAR"].shape[1] // 2, planes["STAR"].shape[0] // 2
        small = lambda a: cv2.resize(a, shape, interpolation=cv2.INTER_AREA)
        planes = {k: small(a) for k, a in planes.items()}
        extra = None if extra is None else small(extra)
        scale = 2.0
    for name in strengths:
        p = settings(name)
        steps = {k: {} for k in PLACES}

        class Keep(dict):
            def __setitem__(self, step, v):
                for k, (x, y) in PLACES.items():
                    x, y, w, h = (int(q / scale) for q in (x, y, 600, 500))
                    steps[k][step] = picture(v[y : y + h, x : x + w])

        v = chain(planes["STAR"], planes["DUST"], sky, ref, p, extra, scale, Keep())
        rows = [np.hstack([label(a, f"{k} {s}") for s, a in q.items()]) for k, q in steps.items()]
        cv2.imwrite(str(dest / "QA" / f"steps_{name}.png"), np.vstack(rows))
        out = fits.Header() if half else frame.copy()
        for key in ("EXTNAME", "XTENSION", "PCOUNT", "GCOUNT", "CHECKSUM", "DATASUM"):
            out.remove(key, ignore_missing=True)
        out["SKY"], out["REF"], out["TOP"], out["STRENGTH"] = sky, ref, top, name
        out["BUNIT"] = "sRGB"
        out["HISTORY"] = "Display luminance, sRGB encoded 0..1. Use linear() before paint()."
        hdu = fits.PrimaryHDU(v, header=out)
        hdu.writeto(dest / f"luminance_{name}.fits", overwrite=True)
        record = {"source": str(source), "stars": str(stars) if stars else "internal", "sky": sky}
        record |= {"ref": ref, "scale": scale, "parameters": p}
        (dest / f"parameters_{name}.json").write_text(json.dumps(record, indent=1))
        print(name, "mean", round(float(v.mean()), 4), "max", round(float(v.max()), 4), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("source", type=Path, help="FITS with STAR and DUST, header SKY, REF, TOP")
    a.add_argument("dest", type=Path)
    a.add_argument("--strengths", nargs="+", default=list(STRENGTHS), choices=list(STRENGTHS))
    a.add_argument("--stars", type=Path, help="linear star plane when the source is starless")
    a.add_argument("--half", action="store_true", help="quick look at half resolution")
    main(**vars(a.parse_args()))
