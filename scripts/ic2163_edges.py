"""Repair detector defects of the linear wallpaper bands. Stars are not touched.

`build` finds the defects once and saves one FITS file per band with FIX (value),
ALPHA (share of FIX) and CODE (reason). `repair(image, band)` applies them to any
later version of the same band, denoised or not. `cover` rebuilds the estimated
blue corners from newer F555W and F814W images.

Order of preference: drop the one exposure group that disagrees, take the official
MIRI mosaic of the same exposures, average well-measured neighbors, and only outside
the coverage predict from the other bands.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

from scripts.ic2163_fill import crown
from scripts.ic2163_grid import read
from scripts.ic2163_wide import resample

ROOT = Path("/mnt/c/Users/happp/Documents/JWST/IC 2163 + NGC 2207")
WIDE = ROOT / "Work"
HST = Path("/home/corn/HST/outputs")
MASKS = WIDE / "repair_edges/masks"
SHAPE = (2812, 5000)
CODES = {
    1: "one exposure group dropped, value from the others",
    2: "low-weight or empty pixels, weighted mean of neighbors",
    3: "dark streak or lone-exposure cosmic ray in one band only, mean of neighbors",
    4: "disk damaged by the denoiser around an empty pixel, original value",
    5: "official MIRI mosaic of the same exposures",
    6: "ESTIMATE from the other HST bands, no data in this band",
    7: "ESTIMATE by smooth continuation, no data",
    8: "spike of a star outside the frame, model from the group difference subtracted",
}
# Straight spikes in one exposure group: start, end, group, comparison group.
SPIKES = {
    "F555W": [((4560, 1633), (4999, 1480), "F555W_16239_1", "F555W_6483_03_3")],
    "F814W": [((4560, 1633), (4999, 1480), "F814W_16239_1", "F814W_6483_03_3")],
}
STARS = np.s_[430:870, 0:500]  # Bright group owned by the star repair.
# Blue border in pixels: ignored below, full weight above. F336W is too bright over 50 px.
RIM = {"F439W": (6, 26), "F336W": (10, 50)}


# --- small tools -------------------------------------------------------------


def blur(a, s):
    return cv2.GaussianBlur(np.asarray(a, "f4"), (0, 0), s, borderType=cv2.BORDER_REFLECT)


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def grow(mask, r):
    return cv2.dilate(mask.astype("uint8"), disk(r)) > 0


def around(a, size=15, soft=0.05):
    """Median background. Values pass through 8-bit asinh, good to a few percent."""
    z = np.arcsinh(np.nan_to_num(a) / soft)
    lo, hi = (float(v) for v in np.percentile(z[::7, ::7], (0.01, 99.9)))
    q = np.uint8(np.clip((z - lo) / (hi - lo), 0, 1) * 255 + 0.5)
    q = blur(cv2.medianBlur(q, size), 1.5) / 255
    return (soft * np.sinh(q * (hi - lo) + lo)).astype("f4")


def neighbors(a, w, scales=(1.2, 2.5, 5, 10)):
    """Weighted mean of nearby pixels at the smallest scale that has support."""
    out = np.full(a.shape, np.nan, "f4")
    value = np.where(w > 0, np.nan_to_num(a) * w, 0).astype("f4")
    solid = (w > 0).astype("f4")
    for s in scales:
        near = blur(solid, s) > 0.25
        use = np.isnan(out) & near
        out[use] = (blur(value, s) / np.maximum(blur(w, s), 1e-20))[use]
    return out


def enclosed(gap, limit=400):
    """Small gaps that do not reach the frame edge."""
    n, label, stats, _ = cv2.connectedComponentsWithStats(gap.astype("uint8"), connectivity=8)
    x, y, w, h, area = stats.T
    good = area <= limit
    good &= (x > 0) & (y > 0) & (x + w < gap.shape[1]) & (y + h < gap.shape[0])
    good[0] = False
    return good[label]


def distance(mask):
    """Pixels to the nearest uncovered pixel. The frame edge is not a border."""
    p = np.pad(mask.astype("uint8"), 1, mode="edge")
    return cv2.distanceTransform(p, cv2.DIST_L2, 5)[1:-1, 1:-1]


def smooth(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


# --- HST exposure groups -----------------------------------------------------


def confidence(wt):
    return np.minimum(wt / np.percentile(wt[wt > 0][::7], 80), 1.0)


def inner(c, size):
    mask = cv2.morphologyEx((c > 0.18).astype("uint8"), cv2.MORPH_CLOSE, np.ones((size, size), "uint8"))
    return cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]


def rim_profile(samples):
    values = [b if abs(t - b) < abs(t) and b < 0 and d < 32 else 0.0 for d, b, t, n in samples]
    return [s[0] for s in samples] + [40.0], values + [0.0]


def group(folder, band, row, edges):
    """One exposure group exactly as the archived mosaic used it: value, weight, slice."""
    with fits.open(folder / "layers" / f"{row['name']}.fits") as h:
        a, wt = h[0].data.astype("f4"), h["WHT"].data.astype("f4")
        count = np.bitwise_count(h["CTX"].data.astype("uint8"))
        y, x = h[0].header["YSTART"], h[0].header["XSTART"]
    s = np.s_[y : y + a.shape[0], x : x + a.shape[1]]
    c = confidence(wt)
    a = a - row["subtract"]
    ok = np.isfinite(a) & (c > 0)

    def soft(z):
        z = np.where(ok, z, 0).astype("f4")
        if row["sigma"] < 0.15:
            return z
        return cv2.GaussianBlur(z, (0, 0), row["sigma"], borderType=cv2.BORDER_CONSTANT)

    gain = soft(c)
    m = np.divide(soft(np.nan_to_num(a) * c), gain, out=np.zeros_like(gain), where=ok & (gain > 0))
    if "6483" in row["name"]:
        kind = "PC1" if row["name"].endswith("_1") else "WF"
        bias = np.interp(inner(c, 11), *rim_profile(edges[f"{band}_{kind}"])).astype("f4")
        up, back = np.arange(40), np.arange(40)[::-1]
        bias[:40] *= np.minimum(1, (up + y) / 40)[:, None]
        bias[-40:] *= np.minimum(1, (back + SHAPE[0] - s[0].stop) / 40)[:, None]
        bias[:, :40] *= np.minimum(1, (up + x) / 40)
        bias[:, -40:] *= np.minimum(1, (back + SHAPE[1] - s[1].stop) / 40)
        m = m - bias
    taper = np.maximum(0.0001, np.clip((inner(c, 13) - 5) / 35, 0, 1) ** 2)
    w = np.where(ok & (gain > 0), c * taper / row["noise"] ** 2, 0).astype("f4")
    return np.where(w > 0, m, 0).astype("f4"), w, count, s


def noise(a, w, med):
    """Robust local grain. Near bright sources it includes real structure."""
    rough = np.where(w > 0, np.abs(np.nan_to_num(a) - med), 0)
    return np.maximum(1.4826 * around(rough, 31, 0.02), 0.01)


def quiet(other):
    """True where a second band shows no compact source, so nothing real can be lost."""
    med = around(other)
    z = np.where(np.isfinite(other), blur(np.nan_to_num(other), 1) - med, 0)
    grain = np.maximum(1.4826 * around(np.abs(z), 31, 0.02), 0.005)
    return cv2.dilate(z / grain, disk(4)) < 3.3


def cores(fix, empty, level=10.0):
    """Close empty pixels in bright star cores without the dent of a plain mean."""
    n, label, stats, middle = cv2.connectedComponentsWithStats(empty.astype("uint8"), connectivity=8)
    done = np.zeros(fix.shape, bool)
    for k in range(1, n):
        if stats[k, 4] > 200:
            continue
        x, y = (int(round(v)) for v in middle[k])
        s = np.s_[max(0, y - 20) : y + 20, max(0, x - 20) : x + 20]
        hole = label[s] == k
        rim = grow(hole, 2) & ~hole & ~empty[s]
        if hole.sum() and rim.sum() > 6 and np.median(fix[s][rim]) > level:
            part = np.where(empty[s], np.nan, fix[s])
            filled = crown(part, hole)
            top = 3 * np.max(fix[s][rim])
            fix[s][hole] = np.minimum(filled[hole], top)
            done[s] |= hole
    return done


def disagree(folder, band, a, w, med, sigma, calm):
    """Mosaic without the one group that departs from both the others and the area.

    `calm` marks places without a source in the second band. A departure at a source
    seen there too is a moving or variable star and stays.
    """
    rows = json.loads((folder / "matched205" / f"{band}.json").read_text())["layers"]
    edges = json.loads((HST / "v6/edges.json").read_text())
    total = np.nan_to_num(a) * w
    gain, best, left = np.zeros_like(w), np.zeros_like(w), np.zeros_like(w)
    top, den, many = np.zeros_like(w), np.zeros_like(w), np.zeros_like(w)
    for row in rows:
        m, v, count, s = group(folder, band, row, edges)
        top[s] += m * v
        den[s] += v
        many[s] += np.where(count > 1, v, 0)
        rest_w = w[s] - v
        ok = (v > 0) & (rest_w > 0.02 * w[s]) & (rest_w > 1)
        rest = np.where(ok, (total[s] - m * v) / np.maximum(rest_w, 1e-3), 0)
        level = 0.08 * np.maximum(np.minimum(rest, m), 0)
        err = np.sqrt(1 / np.maximum(rest_w, 1e-3) + row["noise"] ** 2 + level**2)
        d = np.where(ok, np.abs(a[s] - rest), 0)
        hit = ok & (np.abs(m - rest) > 4.5 * err) & (d > 3 * sigma[s]) & (d > gain[s])
        hit &= np.abs(rest - med[s]) < 0.4 * d
        hit &= calm[s]
        hit = grow(hit, 4) & ok & (d >= gain[s]) & (d > 0)  # The wings go with the core.
        gain[s][hit], best[s][hit], left[s][hit] = d[hit], rest[hit], rest_w[hit]
    replay = np.nanmax(np.abs(np.divide(top, den, where=den > 0, out=np.full_like(top, np.nan)) - a))
    return gain > 0, best, left, many < 0.1 * w, float(replay)


def optical(band, a, w, other):
    """FIX, CODE and a report for F555W or F814W. `other` is the second band."""
    empty = ~np.isfinite(a)
    med = around(a)
    sigma = noise(a, w, med)
    fix, code = np.nan_to_num(a), np.zeros(a.shape, "uint8")
    bright = grow(np.nan_to_num(a) > 50, 60)
    bright[STARS] = True
    m2, calm = around(other), quiet(other)
    hit, best, left, lone, replay = disagree(HST / "v12_clean", band, a, w, med, sigma, calm)
    n, label = cv2.connectedComponents(hit.astype("uint8"), connectivity=8)
    whole = np.bincount(label.ravel(), (~calm | bright).ravel(), n) == 0
    whole[0] = False
    hit = whole[label]  # All of a source or none of it.
    fix[hit], code[hit] = best[hit], 1
    w = np.where(hit, left, w).astype("f4")

    solid = cv2.morphologyEx(w, cv2.MORPH_CLOSE, disk(8))
    # Dropouts are small. A long low-weight strip is only the taper along a chip border.
    low = enclosed((w < 0.35 * solid) & (solid > 1), 120) | enclosed(empty)
    near = neighbors(fix, np.where(low | empty, 0, w))
    source = fix - near > 5 / np.sqrt(np.maximum(w, 1e-3))
    source = ~empty & (source | ((fix > near) & ~calm))
    use = low & np.isfinite(near) & ~source
    fix[use], code[use] = near[use], 2

    med = around(np.where(empty & (code == 0), 0, fix))
    depth = (fix - med) / sigma
    tail = (depth < -2.5) | (blur(depth, 1.2) < -2)
    dark = cv2.connectedComponentsWithStats(tail.astype("uint8"), connectivity=8)
    n, label, stats, _ = dark
    seed = np.bincount(label.ravel(), (depth < -5).ravel(), n) > 0
    here = (med - fix) / np.maximum(med, 0.1)
    there = (m2 - np.nan_to_num(other)) / np.maximum(m2, 0.1)
    size = np.maximum(np.bincount(label.ravel(), minlength=n), 1)
    ours, theirs = (np.bincount(label.ravel(), z.ravel(), n) / size for z in (here, there))
    good = seed & (stats[:, 4] <= 300) & (theirs < 0.3 * ours)
    good[0] = False
    streak = grow(good[label], 1)
    # A cosmic ray in a lone exposure: compact, bright, and absent from the other band.
    excess = fix - med
    core = lone & (excess > 6 * sigma) & (excess > 0.15) & np.isfinite(other) & (m2 < 1)
    core &= calm
    streak |= grow(core, 4) & (excess > sigma)
    streak &= ~bright & ~empty
    near = neighbors(fix, np.where(streak | (empty & (code == 0)), 0, w))
    fix[streak], code[streak] = near[streak], 3

    code[cores(fix, enclosed(empty))] = 2
    ring = grow(enclosed(empty), 10) & (code == 0) & ~empty
    code[ring] = 4
    info = {"replay_max_difference": replay, "bright_area_skipped": float(bright.mean())}
    return fix.astype("f4"), code, info


# --- estimates outside the coverage ------------------------------------------


def bins(a, k=8):
    h, w = (n // k * k for n in a.shape)
    return a[:h, :w].reshape(h // k, k, w // k, k).mean((1, 3))


def spike(m, n, w_m, w_n, p0, p1, half=9):
    """Mean profile across a straight spike, slowly varying along it, on the mosaic grid."""
    p0, p1 = np.array(p0, float), np.array(p1, float)
    size = int(np.hypot(*(p1 - p0)))
    u = (p1 - p0) / size
    s, t = np.meshgrid(np.arange(size), np.arange(-half, half + 1))
    x, y = (p0[k] + u[k] * s + (-u[1], u[0])[k] * t for k in (0, 1))
    # Without the comparison group the sides of the strip still remove the background.
    d = np.where(w_m > 0, np.where(w_n > 0, m - n, m), 0).astype("f4")
    strip = cv2.remap(d, x.astype("f4"), y.astype("f4"), cv2.INTER_LINEAR)
    side = np.abs(t[:, 0]) > 6
    strip -= np.median(strip[side], 0)
    def pad(z):  # Odd reflection keeps a slope running through the end of the strip.
        return np.pad(z, ((0, 0), (half + 6,) * 2), mode="reflect", reflect_type="odd")

    wide = pad(strip)
    mid = np.stack([np.median(wide[:, i : i + 2 * half + 13], 1) for i in range(size)], 1)
    mid = cv2.GaussianBlur(pad(mid).astype("f4"), (0, 0), sigmaX=5, sigmaY=0.5)
    mid = np.maximum(mid[:, half + 6 : -half - 6], 0)
    mid *= smooth((6.5 - np.abs(t)) / 2.5) * smooth(s / 60)
    yy, xx = np.mgrid[: m.shape[0], : m.shape[1]].astype("f4")
    a = (xx - p0[0]) * u[0] + (yy - p0[1]) * u[1]
    b = (yy - p0[1]) * u[0] - (xx - p0[0]) * u[1] + half
    a, b = a.astype("f4"), b.astype("f4")
    return cv2.remap(mid.astype("f4"), a, b, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * (
        np.abs(b - half) < half
    ) * (a > 0)


def spikes(band, w):
    """Light to subtract from the mosaic, scaled by the share of the affected group."""
    out = np.zeros(SHAPE, "f4")
    rows = json.loads((HST / "v12_clean/matched205" / f"{band}.json").read_text())["layers"]
    rows = {row["name"]: row for row in rows}
    edges = json.loads((HST / "v6/edges.json").read_text())
    for p0, p1, first, second in SPIKES.get(band, ()):
        box = np.s_[1440:1660, 4540:5000]
        z = []
        for name in (first, second):
            m, v, _, s = group(HST / "v12_clean", band, rows[name], edges)
            full = np.zeros((2, *SHAPE), "f4")
            full[0][s], full[1][s] = m, v
            z.append(full[(slice(None), *box)].copy())
        shift = np.array([4540, 1440])
        model = spike(z[0][0], z[1][0], z[0][1], z[1][1], p0 - shift, p1 - shift)
        out[box] += model * z[0][1] / np.maximum(w[box], 1e-3)
    return out


def predict(y, guides, good, reach=120, k=8, pull=0.02):
    """Local linear relation between bands, pulled to one relation for faint light."""
    x = [np.ones(y.shape, "f4")] + [blur(np.nan_to_num(g), 1.5) for g in guides]
    n = len(x)
    mass = bins(good.astype("f4"), k)
    cells = [bins(np.where(good, p, 0), k) / np.maximum(mass, 1e-3) for p in x]
    goal = bins(np.where(good, np.nan_to_num(y), 0), k) / np.maximum(mass, 1e-3)
    g = np.where(mass > 0.6, 1 / (0.1**2 + (0.2 * cells[1]) ** 2), 0)
    faint = (g > 0) & (goal < 1.5)
    m = np.stack([c[faint] for c in cells], 1) * np.sqrt(g[faint])[:, None]
    base = np.linalg.lstsq(m, goal[faint] * np.sqrt(g[faint]), rcond=None)[0]
    miss = goal - sum(b * c for b, c in zip(base, cells))
    left, right = np.empty((*g.shape, n, n)), np.empty((*g.shape, n))
    for i in range(n):
        right[..., i] = blur(g * cells[i] * miss, reach / k)
        for j in range(n):
            left[..., i, j] = blur(g * cells[i] * cells[j], reach / k)
    scale = (m**2).sum(0) / faint.sum()
    left += np.diag(pull * np.maximum(scale, 1e-6))
    extra = np.linalg.solve(left, right[..., None])[..., 0]
    out = np.zeros(y.shape, "f4")
    for i in range(n):
        c = cv2.resize((extra[..., i] + base[i]).astype("f4"), y.shape[::-1])
        out += c * x[i]
    return out, base


def carry(d, good):
    """Extend a difference beyond its support. It fades to zero with distance."""
    out = np.zeros(d.shape, "f4")
    for s in (40, 10):
        rest = np.where(good, d - out, 0)
        out += blur(rest, s) / (blur(good, s) + 0.1)
    return out


def cover(blue, v, i, width=(6, 26)):
    """Fill the missing blue corners and retire the biased border of the coverage.

    Returns the full image, the share of the estimate and the relation used. The
    estimate holds only structure seen in F555W and F814W.
    """
    have = np.isfinite(blue)
    solid = cv2.morphologyEx(np.pad(have, 9, mode="edge").astype("uint8"), cv2.MORPH_CLOSE, disk(4))
    depth = distance(solid[9:-9, 9:-9] > 0)
    good = have & (depth > width[1])
    v = np.minimum(v, 3 * np.abs(i) + 0.5)  # Bleed trails exist in F555W only.
    model, base = predict(blue, (v, i), good)
    good &= ~grow(np.nan_to_num(v) > 2.5, 12)  # Star wings differ, so carry sky only.
    both = np.isfinite(v) & np.isfinite(i)
    limit = 0.5 + 0.5 * np.abs(model)
    model += carry(np.clip(np.nan_to_num(blue) - model, -limit, limit), good & both)
    keep = np.where(have, smooth((depth - width[0]) / (width[1] - width[0])), 0)
    out = np.where(have, blue, 0) * keep + model * (1 - keep)
    return out.astype("f4"), (1 - keep).astype("f4"), base


def extend(a, good):
    """Smooth continuation for a corner that no band covers."""
    out = neighbors(a, good.astype("f4"), (4, 8, 16, 32, 64, 128))
    return blur(out, 3)


# --- MIRI --------------------------------------------------------------------


def infrared(a, official):
    """Hot and dark pixels plus open gaps, from the official mosaic where it differs."""
    d = np.where(np.isfinite(a) & np.isfinite(official), a - official, np.nan)
    ok = np.isfinite(d)
    mid = float(np.median(d[ok]))
    z = np.uint8(np.clip((np.where(ok, d, mid) - mid) / 1.6 + 0.5, 0, 1) * 255 + 0.5)
    base = blur(cv2.medianBlur(z, 21), 4) / 255 * 1.6 - 0.8 + mid
    off = np.nan_to_num(d - base)
    rough = np.abs(off)
    sigma = 1.25 * blur(np.minimum(rough, 5 * np.median(rough)), 12)
    level = around(a)
    sharp = np.nan_to_num(a) - level
    calm = np.nan_to_num(official + base) - level
    # On bright emission a small width or position mismatch explains part of the difference.
    o = np.where(np.isfinite(official), official + base, level).astype("f4")
    slope = np.hypot(cv2.Sobel(o, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(o, cv2.CV_32F, 0, 1) / 8)
    sigma = np.hypot(sigma, 0.35 * slope + 0.35 * np.abs(o - blur(o, 1.5)) + 0.015 * np.abs(o))
    seed = ok & (rough > 6 * sigma) & (np.abs(calm) < 0.35 * np.abs(sharp)) & (sharp * off > 0)
    part = grow(seed, 2) & ok & (rough > 2 * sigma)
    hot = grow(part, 1) & ok & (np.nan_to_num(a) < 20)
    fix, code = np.nan_to_num(a), np.zeros(a.shape, "uint8")
    fix[hot], code[hot] = (official + base)[hot], 5
    gap = ~np.isfinite(a)
    # The official mosaic turns bright or dark along its own border, so stop short of it.
    use = gap & (distance(np.isfinite(official)) > 8)
    offset = carry(np.where(ok, d - mid, 0), ok) + mid
    fix[use], code[use] = (official + offset)[use], 5
    rest = gap & ~use
    if rest.any():
        clean = distance(~rest) > 4
        fix[rest] = neighbors(level, clean.astype("f4"), (24, 48, 96))[rest]
        code[rest] = 7
    return fix.astype("f4"), code, {"compact": int(cv2.connectedComponents(hot.astype("uint8"))[0] - 1)}


# --- files -------------------------------------------------------------------


def paths():
    out = {b: WIDE / "HST_v12_graxpert" / f"{b}.fits" for b in ("F555W", "F814W")}
    out |= {b: WIDE / "HST_blue_v2" / f"{b}.fits" for b in ("F439W", "F336W")}
    return out | {b: WIDE / "MIRI_v5_mended" / f"{b}.fits" for b in ("F770W", "F1130W", "F1500W")}


def plane(band):
    """The band in use, with its header."""
    with fits.open(paths()[band]) as h:
        hdu = next(x for x in h if x.data is not None and x.data.ndim == 2)
        return hdu.data.astype("f4"), hdu.header.copy()


def original(band):
    folder = "v12_clean" if band in ("F555W", "F814W") else "v12"
    with fits.open(HST / folder / "matched205" / f"{band}.fits") as h:
        return h["SCI"].data.astype("f4"), h["WHT"].data.astype("f4")


def save(folder, band, fix, alpha, code, info, less=None):
    folder.mkdir(parents=True, exist_ok=True)
    head = fits.Header({"FILTER": band})
    for k, text in CODES.items():
        head[f"CODE{k}"] = (int((code == k).sum()), "pixels")
        head["HISTORY"] = f"CODE {k}: {text}"
    used = alpha > 0
    planes = {"FIX": np.where(used, fix, 0).astype("f4"), "ALPHA": alpha.astype("f4"), "CODE": code}
    hdus = [fits.PrimaryHDU(header=head)]
    if less is not None:
        planes["LESS"] = less
        code[(code == 0) & (less > 0)] = 8
    for name, z in planes.items():
        level = {} if z.dtype == np.uint8 else {"quantize_level": 0}
        hdus.append(fits.CompImageHDU(z, name=name, compression_type="GZIP_2", **level))
    fits.HDUList(hdus).writeto(folder / f"{band}.fits", overwrite=True)
    info = info | {CODES[k]: int((code == k).sum()) for k in CODES if (code == k).any()}
    (folder / f"{band}.json").write_text(json.dumps(info, indent=2))
    print(band, json.dumps(info), flush=True)


def repair(image, band, masks=MASKS):
    """Repaired copy of any version of a band on the wallpaper frame."""
    with fits.open(Path(masks) / f"{band}.fits") as h:
        fix, alpha = h["FIX"].data, h["ALPHA"].data
        less = h["LESS"].data if "LESS" in h else None
        use = alpha > 0
        out = np.array(image, "f4")
        old = np.where(np.isfinite(out[use]), out[use], fix[use])
        out[use] = old + alpha[use] * (fix[use] - old)
    if less is not None:
        out -= less
    return out


def build_optical(masks):
    raw = {b: original(b) for b in ("F555W", "F814W")}
    made = {}
    for band, second in (("F814W", "F555W"), ("F555W", "F814W")):
        made[band] = optical(band, *raw[band], raw[second][0])
    full = {}
    for band, second in (("F814W", "F555W"), ("F555W", "F814W")):
        fix, code, _ = made[band]
        open_gap = ~np.isfinite(raw[band][0]) & (code == 0)
        open_gap |= distance(~open_gap) < 5  # The outermost pixels are unreliable.
        full[band] = np.where(open_gap, np.nan, fix)
    for band, second in (("F814W", "F555W"), ("F555W", "F814W")):
        fix, code, info = made[band]
        mine, guide = full[band], full[second]
        good = np.isfinite(mine) & np.isfinite(guide)
        gap = ~np.isfinite(mine)
        seen = gap & np.isfinite(guide)
        if seen.any():
            depth = distance(np.isfinite(mine))
            good &= depth > 8
            model, base = predict(mine, (guide,), good)
            model += carry(np.clip(np.nan_to_num(mine) - model, -0.5, 0.5), good)
            fix[seen], code[seen] = model[seen], 6
            info["relation"] = base.tolist()
        rest = gap & ~seen
        fix[rest], code[rest] = extend(fix, ~rest)[rest], 7
        less = spikes(band, raw[band][1])
        less[code > 0] = np.where(code == 4, less, 0)[code > 0]
        save(masks, band, fix, (code > 0).astype("f4"), code, info, less)


def build_blue(masks):
    v, i = (repair(plane(b)[0], b, masks) for b in ("F555W", "F814W"))
    calm = quiet(v) & quiet(i)
    for band in ("F439W", "F336W"):
        a, _ = plane(band)
        w = original(band)[1]
        have = np.isfinite(a)
        solid = cv2.morphologyEx(w, cv2.MORPH_CLOSE, disk(8))
        low = enclosed(~have) | (have & enclosed((w < 0.2 * solid) & (solid > 0), 5000))
        z = np.nan_to_num(a)  # Single hot or dark pixels, sharper than any source.
        dot = z - cv2.medianBlur(z, 5)
        grain = np.maximum(1.4826 * around(np.abs(dot), 31, 0.02), 0.01)
        sharp = (np.abs(dot) > 7 * grain) & (np.abs(dot) > 0.7 * np.abs(z - around(z)))
        low |= have & sharp & (calm | (dot < 0))
        near = neighbors(a, np.where(low | ~have, 0, 1).astype("f4"))
        code = np.where(low, 2, 0).astype("uint8")
        clean = np.where(low, near, a)
        out, share, base = cover(clean, v, i, RIM[band])
        code[share > 0] = 6
        alpha = np.where(code > 0, 1, 0)
        save(masks, band, out, alpha, code, {"relation": base.tolist()})


def build_miri(masks):
    info = json.loads((WIDE / "MIRI_v5_mended/wide.json").read_text())
    for band in ("F770W", "F1130W", "F1500W"):
        a, ref, _ = read(paths()[band])
        name = f"jw06553-o001_t001_miri_{band.lower()}_i2d.fits"
        official, w, _ = read(ROOT / "00_MAST/JWST_6553_I2D" / name)
        other = resample(official, w, ref, a.shape, info[band]["shift_px"])
        fix, code, more = infrared(a, other)
        save(masks, band, fix, (code > 0).astype("f4"), code, more)


def write(dest, masks):
    """Repaired bands in the folder layout that `ic2163_components` reads."""
    for band, path in paths().items():
        a, head = plane(band)
        out = repair(a, band, masks)
        with fits.open(masks / f"{band}.fits") as h:
            code = np.array(h["CODE"].data)
        kept = code == 0
        assert np.array_equal(out[kept], a[kept], equal_nan=True)
        for key in ("CHECKSUM", "DATASUM", "EXTNAME", "XTENSION", "PCOUNT", "GCOUNT"):
            head.remove(key, ignore_missing=True)
        head["HISTORY"] = "Detector defects repaired by scripts/ic2163_edges.py."
        head["HISTORY"] = "REPAIR codes 6 and 7 are estimates, not observations."
        for k, text in CODES.items():
            head["HISTORY"] = f"REPAIR {k}: {text}"
        note = fits.ImageHDU(code, name="REPAIR")
        if path.parent.name.startswith("MIRI"):
            seen = np.isfinite(out).astype("uint8")
            hdus = [fits.PrimaryHDU(out, head), fits.ImageHDU(seen, name="FOOTPRINT"), note]
        else:
            hdus = [fits.PrimaryHDU(), fits.ImageHDU(out, head, name="DISPLAY"), note]
        folder = dest / path.parent.name
        folder.mkdir(parents=True, exist_ok=True)
        fits.HDUList(hdus).writeto(folder / path.name, overwrite=True, checksum=True)


def main(dest, steps):
    cv2.setNumThreads(3)
    masks = dest / "masks"
    for step in steps:
        {
            "optical": lambda: build_optical(masks),
            "blue": lambda: build_blue(masks),
            "miri": lambda: build_miri(masks),
            "write": lambda: write(dest, masks),
        }[step]()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=MASKS.parent)
    p.add_argument("--steps", nargs="+", default=["optical", "blue", "miri", "write"])
    main(**vars(p.parse_args()))
