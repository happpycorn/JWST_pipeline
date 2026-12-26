"""Compare the exposure groups behind one HST mosaic, and drop what a single group added.

A `Stack` replays the mosaic from its saved layers: value, WHT and CTX per group, plus the
offset, blur and noise that the combination used.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

from Toolkit.color import smoothstep
from Toolkit.repair import (
    around,
    blur,
    cores,
    disk,
    enclosed,
    grow,
    neighbors,
    noise,
    quiet,
)


@dataclass(frozen=True)
class Stack:
    layers: Path  # Folder with <name>.fits of every exposure group
    rows: list  # Offset, blur and noise of each group, from the record of the combination
    shape: tuple
    # Level offsets beside the chip rim, as (depth, bias, ...) rows by group name.
    rims: dict = field(default_factory=dict)

    @classmethod
    def read(cls, folder, record, shape, rims=None):
        rows = json.loads(Path(record).read_text())["layers"]
        return cls(Path(folder), rows, shape, rims or {})


def confidence(wt):
    return np.minimum(wt / np.percentile(wt[wt > 0][::7], 80), 1.0)


def inner(c, size):
    mask = cv2.morphologyEx(
        (c > 0.18).astype("uint8"), cv2.MORPH_CLOSE, np.ones((size, size), "uint8")
    )
    return cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]


def rim_profile(samples):
    # Limit the correction to bins that independently show the same signed deficit.
    values = [b if abs(t - b) < abs(t) and b < 0 and d < 32 else 0.0 for d, b, t, n in samples]
    return [s[0] for s in samples] + [40.0], values + [0.0]


def group(stack, row):
    """One exposure group exactly as the mosaic used it: value, weight, count, slice."""
    with fits.open(stack.layers / f"{row['name']}.fits") as h:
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
    if row["name"] in stack.rims:
        bias = np.interp(inner(c, 11), *rim_profile(stack.rims[row["name"]])).astype("f4")
        up, back = np.arange(40), np.arange(40)[::-1]
        bias[:40] *= np.minimum(1, (up + y) / 40)[:, None]
        bias[-40:] *= np.minimum(1, (back + stack.shape[0] - s[0].stop) / 40)[:, None]
        bias[:, :40] *= np.minimum(1, (up + x) / 40)
        bias[:, -40:] *= np.minimum(1, (back + stack.shape[1] - s[1].stop) / 40)
        m = m - bias
    taper = np.maximum(0.0001, np.clip((inner(c, 13) - 5) / 35, 0, 1) ** 2)
    w = np.where(ok & (gain > 0), c * taper / row["noise"] ** 2, 0).astype("f4")
    return np.where(w > 0, m, 0).astype("f4"), w, count, s


def disagree(stack, a, w, med, sigma, calm):
    """Mosaic without the one group that departs from both the others and the area.

    `calm` marks places without a source in the second band. A departure at a source
    seen there too is a moving or variable star and stays.
    """
    total = np.nan_to_num(a) * w
    gain, best, left = np.zeros_like(w), np.zeros_like(w), np.zeros_like(w)
    top, den, many = np.zeros_like(w), np.zeros_like(w), np.zeros_like(w)
    for row in stack.rows:
        m, v, count, s = group(stack, row)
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
    replay = np.nanmax(
        np.abs(np.divide(top, den, where=den > 0, out=np.full_like(top, np.nan)) - a)
    )
    return gain > 0, best, left, many < 0.1 * w, float(replay)


def defects(stack, a, w, other, keep=()):
    """FIX, CODE and a report for one mosaic with weight w. `other` is a second band.

    keep: slices of the image that another step owns, such as bright stars.
    """
    empty = ~np.isfinite(a)
    med = around(a)
    sigma = noise(a, w, med)
    fix, code = np.nan_to_num(a), np.zeros(a.shape, "uint8")
    bright = grow(np.nan_to_num(a) > 50, 60)
    for part in keep:
        bright[part] = True
    m2, calm = around(other), quiet(other)
    hit, best, left, lone, replay = disagree(stack, a, w, med, sigma, calm)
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
    mid *= smoothstep((6.5 - np.abs(t)) / 2.5) * smoothstep(s / 60)
    yy, xx = np.mgrid[: m.shape[0], : m.shape[1]].astype("f4")
    a = (xx - p0[0]) * u[0] + (yy - p0[1]) * u[1]
    b = (yy - p0[1]) * u[0] - (xx - p0[0]) * u[1] + half
    a, b = a.astype("f4"), b.astype("f4")
    return (
        cv2.remap(mid.astype("f4"), a, b, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        * (np.abs(b - half) < half)
        * (a > 0)
    )


def spikes(stack, w, lines):
    """Light of straight spikes to subtract, scaled by the share of the affected group.

    lines: (start, end, affected group, comparison group, slices around the spike).
    """
    out = np.zeros(stack.shape, "f4")
    rows = {row["name"]: row for row in stack.rows}
    for p0, p1, first, second, box in lines:
        z = []
        for name in (first, second):
            m, v, _, s = group(stack, rows[name])
            full = np.zeros((2, *stack.shape), "f4")
            full[0][s], full[1][s] = m, v
            z.append(full[(slice(None), *box)].copy())
        shift = np.array([box[1].start, box[0].start])
        model = spike(z[0][0], z[1][0], z[0][1], z[1][1], p0 - shift, p1 - shift)
        out[box] += model * z[0][1] / np.maximum(w[box], 1e-3)
    return out
