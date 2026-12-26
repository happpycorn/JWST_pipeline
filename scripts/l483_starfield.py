"""Rebuild the L483 star field with the N159 V5.1 measurement and 54F/55 PSF.

Method and constants come from N159 (35_N159_V5_1/source/measure.py,
n159/stars.py and n159/render.cpp). Only the spike angles, canvas, band
conversion and amplitude scale belong to L483.

  python scripts/l483_starfield.py detect    # bright.csv and candidates.npz
  python scripts/l483_starfield.py angles    # angles.json
  python scripts/l483_starfield.py catalog [--starless DIR]
  python scripts/l483_starfield.py render    # stars_stretched.fits, preview.png

Positions are zero-based, bottom-up pixels of the common grid, 4841 wide and 4656 high.
"""

import argparse
import ctypes as ct
import json
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
from astropy.io import fits
from scipy import ndimage as nd
from scipy.spatial import cKDTree

BANDS = ("F115W", "F187N", "F200W", "F335M", "F444W", "F470N")
WORK = Path.home() / "l483_work"
GRID = WORK / "grid2"
OUT = WORK / "stars"
RECIPE = Path(
    "/mnt/c/Users/happp/Documents/JWST/Proposal 5114/55_N159_Global54F/recipe"
)
UNIT = 1e6 / 65535  # MJy/sr to the units used by the N159 measurements
WIDTH, HEIGHT = 4841, 4656
SIGMA = (1.0, 1.0, 1.0, 1.7, 2.0, 2.1)  # matched-filter width, pixels
PROTOSTAR = (3195.0, 2381.0)
HALF = 40


def load(band, folder=GRID):
    with fits.open(folder / f"{band}.fits") as h:
        a = h["DISPLAY"].data.astype("f4")
        foot = h["FOOTPRINT"].data > 0
    return a, foot & np.isfinite(a)


def fill(a, good):
    """Fill gaps from their surroundings, for detection only."""
    v = np.where(good, a, 0).astype("f4")
    w = good.astype("f4")
    out = v.copy()
    todo = ~good
    for s in (1.5, 4, 12, 40):
        n = cv.GaussianBlur(w, (0, 0), s)
        ok = todo & (n > 0.05)
        out[ok] = (cv.GaussianBlur(v, (0, 0), s) / np.maximum(n, 1e-6))[ok]
        todo &= ~ok
    out[todo] = np.median(a[good])
    return out


def blockstat(d, good, size=96):
    """Local robust scatter, smoothly interpolated."""
    ny, nx = (np.array(d.shape) + size - 1) // size
    s = np.full((ny, nx), np.nan, "f4")
    for j in range(ny):
        for i in range(nx):
            r = np.s_[j * size : (j + 1) * size, i * size : (i + 1) * size]
            v = d[r][good[r]]
            if len(v) > size * size // 5:
                s[j, i] = 1.4826 * np.median(np.abs(v - np.median(v)))
    s[~np.isfinite(s)] = np.nanmedian(s)
    s = cv.resize(nd.median_filter(s, 3), (nx * size, ny * size), interpolation=cv.INTER_LINEAR)
    return s[: d.shape[0], : d.shape[1]]


def stamps(a, x, y, half):
    """Bilinear stamps centred on fractional positions. Outside is NaN."""
    out = np.full((len(x), 2 * half + 1, 2 * half + 1), np.nan, "f4")
    for i, (u, v) in enumerate(zip(x, y)):
        m = np.float32([[1, 0, u - half], [0, 1, v - half]])
        out[i] = cv.warpAffine(
            a, m, (2 * half + 1,) * 2,
            flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
            borderMode=cv.BORDER_CONSTANT, borderValue=float("nan"),
        )
    return out


def radius(half):
    v, u = np.mgrid[-half : half + 1, -half : half + 1]
    return np.hypot(u, v)


def saturated(a, good, foot_inner):
    """Compact gaps whose rim is far brighter than their surroundings."""
    label, n = nd.label(~good & foot_inner)
    if not n:
        return np.empty((0, 3))
    found = []
    for i, box in enumerate(nd.find_objects(label), 1):
        h, w = (s.stop - s.start for s in box)
        size = int((label[box] == i).sum())
        if size < 3 or max(h, w) > 70 or size < 0.3 * h * w:
            continue
        cy, cx = (np.mean(k) for k in np.nonzero(label[box] == i))
        cy, cx = cy + box[0].start, cx + box[1].start
        q = int(max(h, w) / 2 + 14)
        j0, i0 = max(0, int(cy) - q), max(0, int(cx) - q)
        r = np.s_[j0 : int(cy) + q + 1, i0 : int(cx) + q + 1]
        g, v = good[r], a[r]
        hole = label[r] == i
        d = nd.distance_transform_edt(~hole)
        rim = v[g & (d > 0) & (d <= 2.5)]
        far = v[g & (d > 9) & (d <= 14)]
        if len(rim) < 6 or len(far) < 30:
            continue
        f = np.median(far)
        spread = 1.4826 * np.median(np.abs(far - f)) + 1e-3
        # Large gaps sit inside structured wings, so their scatter is not noise.
        level = 12 if size <= 100 else 1.5
        if np.median(rim) - f > max(level * spread, 1.0):
            found.append((cx, cy, size))
    return np.array(found).reshape(-1, 3)


def detect_band(k):
    cv.setNumThreads(1)
    band = BANDS[k]
    a, good = load(band)
    b = fill(a, good)
    s = SIGMA[k]
    d = cv.GaussianBlur(b, (0, 0), s) - cv.GaussianBlur(b, (0, 0), 2.6 * s)
    near = cv.erode(good.astype("u1"), np.ones((3, 3), "u1")) > 0
    noise = blockstat(d, near)
    snr = np.where(near, d / noise, 0).astype("f4")
    peak = (snr > 6) & (snr == cv.dilate(snr, np.ones((5, 5), "u1")))
    y, x = np.nonzero(peak)
    keep = (x > 2) & (y > 2) & (x < WIDTH - 3) & (y < HEIGHT - 3)
    x, y = x[keep], y[keep]
    c, e, w = d[y, x], d[y, x + 1], d[y, x - 1]
    n, q = d[y + 1, x], d[y - 1, x]
    fx = np.clip(0.5 * (e - w) / np.maximum(2 * c - e - w, 1e-9), -0.5, 0.5)
    fy = np.clip(0.5 * (n - q) / np.maximum(2 * c - n - q, 1e-9), -0.5, 0.5)
    whole = nd.binary_fill_holes(cv.morphologyEx(good.astype("u1"), cv.MORPH_CLOSE, np.ones((9, 9), "u1")) > 0)
    inner = cv.erode(whole.astype("u1"), np.ones((9, 9), "u1"), borderValue=0) > 0
    sat = saturated(a, good, inner)
    return x + fx, y + fy, c, snr[y, x], sat


def template(k, cand, limit=90):
    """Median empirical PSF from bright, unsaturated and isolated stars."""
    a, good = load(BANDS[k])
    v = np.where(good, a, np.nan)
    x, y, c, snr, sat = cand
    pts = np.c_[x, y]
    tree = cKDTree(pts)
    order = np.argsort(-c)
    r = radius(HALF)
    chosen = []
    for i in order[:4000]:
        if len(chosen) >= limit:
            break
        if min(x[i], y[i], WIDTH - x[i], HEIGHT - y[i]) < HALF + 5:
            continue
        if len(sat) and np.hypot(*(sat[:, :2] - pts[i]).T).min() < 130:
            continue
        j = [q for q in tree.query_ball_point(pts[i], 28) if q != i]
        if j and c[j].max() > 0.06 * c[i]:
            continue
        u, w = np.rint(pts[i]).astype(int)
        if not good[w - 7 : w + 8, u - 7 : u + 8].all():
            continue
        t = stamps(v, x[i : i + 1], y[i : i + 1], HALF)[0]
        t = t - np.nanmedian(t[(r > 32) & (r <= HALF)])
        f = np.nansum(t[r < 4])
        m = t[(r > 1) & (r < 4)]
        if f <= 0 or np.nanmax(m) > np.nanmax(t[r <= 1.6]):
            continue
        chosen.append(t / f)
    p = np.nanmedian(np.stack(chosen), axis=0)
    p[r > HALF] = 0
    return p.astype("f4"), len(chosen)


def similarity(t, p, r, rmax):
    """Correlation with the PSF after a free scale and constant background."""
    m = (r <= rmax)
    x = t[:, m]
    ok = np.isfinite(x)
    q = np.broadcast_to(p[m], x.shape)
    n = np.maximum(ok.sum(1), 1)
    x0 = np.where(ok, x, 0)
    mx, mq = x0.sum(1) / n, (q * ok).sum(1) / n
    dx = np.where(ok, x - mx[:, None], 0)
    dq = np.where(ok, q - mq[:, None], 0)
    cov, vq, vx = (dx * dq).sum(1), (dq**2).sum(1), (dx**2).sum(1)
    scale = cov / np.maximum(vq, 1e-20)
    return cov / np.sqrt(np.maximum(vq * vx, 1e-30)), scale, ok.mean(1)


def outer_fit(t, p, r, hole):
    """Amplitude of a clipped star from the pixels around its missing core."""
    use = np.isfinite(t) & (hole > 2) & (r < 30) & (p > np.percentile(p[r < 30], 30))
    if use.sum() < 80:
        return np.nan
    x, q = t[use].astype(float), p[use].astype(float)
    w = 1 / (q + 2e-4)  # comparable relative error at every radius
    for _ in range(12):
        g = np.stack([q, np.ones_like(q)], 1)
        sol = np.linalg.lstsq(g * w[:, None], x * w, rcond=None)[0]
        e = np.abs(x - g @ sol) / (q + 2e-4)
        w = 1 / (q + 2e-4) / np.sqrt(1 + (e / (np.median(e) + 1e-12)) ** 2)
    return sol[0]


def merge(cands, tol=2.5):
    """Union of the per-band positions, weighted by detection strength.

    Short-wave positions go first: they split pairs that blend in the long
    channel. A long-wave peak only adds a star where none is within reach.
    """
    out = np.empty((0, 2))
    for group, reach in (((0, 1, 2), tol), ((3, 4, 5), 3.6)):
        p = np.concatenate([np.c_[c[0], c[1], np.minimum(c[3], 300)] for c in (cands[k] for k in group)])
        p = p[np.argsort(-p[:, 2])]
        if len(out):
            p = p[cKDTree(out).query(p[:, :2])[0] > reach]
        tree = cKDTree(p[:, :2])
        used = np.zeros(len(p), bool)
        new = []
        for i in range(len(p)):
            if used[i]:
                continue
            j = np.array([q for q in tree.query_ball_point(p[i, :2], tol) if not used[q]])
            used[j] = True
            new.append(np.average(p[j, :2], axis=0, weights=p[j, 2]))
        out = np.r_[out, np.array(new).reshape(-1, 2)]
    return out


def centre_clipped(v, p, x, y, reach=5):
    """Centre a clipped star by sliding the PSF over its unclipped wings."""
    r = radius(28)
    q = p[HALF - 28 : HALF + 29, HALF - 28 : HALF + 29]
    q = cv.GaussianBlur(np.log(np.maximum(q, 1e-6)), (0, 0), 0.7)
    best = (-9, x, y)
    for step, span in ((1.0, reach), (0.25, 1.0)):
        x0, y0 = best[1:]
        g = np.arange(-span, span + step / 2, step)
        gx, gy = (k.ravel() for k in np.meshgrid(x0 + g, y0 + g))
        t = stamps(v, gx, gy, 28)
        base = np.nanpercentile(t[len(t) // 2], 8)
        hole = nd.binary_dilation(~np.isfinite(t[len(t) // 2]), iterations=2)
        t[:, hole] = np.nan
        c, _, _ = similarity(np.log(np.maximum(t - base, 1e-3)), q, r, 26)
        i = int(np.argmax(c))
        if c[i] > best[0]:
            best = (c[i], gx[i], gy[i])
    return best


def measure(v, p, x, y):
    """V5.1 core and wing on 17 x 17 stamps, wing above the local background.

    Blended neighbours spoil the 6 px correlation, so pairs use the inner 2.5 px.
    """
    n = len(x)
    pts = np.c_[x, y]
    paired = cKDTree(pts).query(pts, k=2)[0][:, 1] < 9 if n > 1 else np.zeros(n, bool)
    core, wing, corr, cover = (np.full(n, np.nan, "f4") for _ in range(4))
    half = 20
    rr = radius(half)
    q = p[HALF - half : HALF + half + 1, HALF - half : HALF + half + 1]
    box = np.zeros_like(rr, bool)
    box[half - 8 : half + 9, half - 8 : half + 9] = True
    outer, ring = box & (rr >= 7), (rr >= 13) & (rr < 19)
    weight = np.clip(4 - rr, 0, 1)
    for m in range(0, n, 2048):
        j = np.s_[m : m + 2048]
        t = stamps(v, x[j], y[j], half)
        with np.errstate(all="ignore"):
            import warnings
            warnings.simplefilter("ignore", RuntimeWarning)
            w = np.nanmedian(t[:, outer], axis=1)
            sky = np.nanmedian(t[:, ring], axis=1)
        c, _, _ = similarity(t, q, rr, 6)
        tight, _, _ = similarity(t, q, rr, 2.5)
        c = np.where(paired[j] & (tight > 0.95), tight, c)
        core[j] = np.nansum((t - w[:, None, None]) * weight, axis=(1, 2)) * UNIT
        wing[j] = (w - sky) * UNIT
        corr[j] = c
        cover[j] = np.isfinite(t[:, rr < 4]).mean(1)
    return core, wing, corr, cover


def measure_band(args):
    """All catalogue columns for one band. Optional starless subtraction."""
    k, pts, clipped, p, starless = args
    cv.setNumThreads(1)
    a, good = load(BANDS[k])
    if starless:
        a = a - load(BANDS[k], Path(starless))[0]
    v = np.where(good, a, np.nan)
    x, y = pts.T
    core, wing, corr, cover = measure(v, p, x, y)
    noise = np.full(len(x), np.nan, "f4")
    d = blockstat(v - cv.GaussianBlur(fill(a, good), (0, 0), 3), good)
    u, w = (np.clip(np.rint(q).astype(int), 0, m - 1) for q, m in ((x, WIDTH), (y, HEIGHT)))
    noise[:] = d[w, u] * UNIT * np.sqrt(np.pi * 12.6)
    r = radius(HALF)
    psf_wing = np.median(p[(r >= 7) & (r < 10)])
    psf_core = ((p - psf_wing) * np.clip(4 - r, 0, 1)).sum()
    fitted = np.zeros(len(x), bool)
    hurt = np.isfinite(cover) & (cover < 0.985) & (cover > 0)
    for i in np.flatnonzero(hurt | clipped):
        t = stamps(v, x[i : i + 1], y[i : i + 1], HALF)[0]
        if np.isfinite(t[r < 4]).mean() > 0.985:
            continue
        hole = nd.distance_transform_edt(np.isfinite(t))
        s = outer_fit(t, p, r, hole)
        if np.isfinite(s) and s > 0:
            core[i], wing[i], fitted[i] = s * psf_core * UNIT, s * psf_wing * UNIT, True
    return core, wing, corr, cover, noise, fitted


def share_blends(pts, core, wing, fitted):
    """Clipped partners were each fitted with the total. Split it as in F200W."""
    core, wing = core.copy(), wing.copy()
    total = np.nan_to_num(core[2]).clip(0)
    share = np.ones(len(pts))
    for i, j in cKDTree(pts).query_pairs(8):
        s = total[i] + total[j]
        if s > 0:
            share[i], share[j] = min(share[i], total[i] / s), min(share[j], total[j] / s)
    for k in (3, 4, 5):
        core[k] = np.where(fitted[k], core[k] * share, core[k])
        wing[k] = np.where(fitted[k], wing[k] * share, wing[k])
    return core, wing


def shadowed(pts, flux, p):
    """Peaks explained by diffraction structure of a brighter neighbour."""
    r = radius(HALF)
    q = cv.dilate(cv.GaussianBlur(p, (0, 0), 0.8), np.ones((5, 5), "u1"))
    sky = np.median(p[r < HALF])
    near = cKDTree(pts)
    bad = np.zeros(len(pts), bool)
    peak = cv.GaussianBlur(p, (0, 0), 0.8).max()
    for i in np.argsort(-flux)[: min(2500, len(pts))]:
        if bad[i] or not np.isfinite(flux[i]):
            continue
        for j in near.query_ball_point(pts[i], HALF - 1):
            # Nothing in the PSF outside 3 px reaches 15 percent of a star.
            if j == i or not 0 < flux[j] < 0.15 * flux[i]:
                continue
            u, v = np.rint(pts[j] - pts[i]).astype(int) + HALF
            if flux[j] * peak < 2.2 * flux[i] * max(q[v, u] - sky, 0):
                bad[j] = True
    return bad


# Star just outside the upper-right data edge. Three spikes meet here. Band
# ratios compare its spikes with those of BRIGHTEST at the same radii.
CORNER = (4694.5, 4316.2)
BRIGHTEST = (959.8, 1626.6)
CORNER_RATIO = (0.3, 5.5, 9.3, 32.0, 80.0, 60.0)
# The lower-right ray brightens towards the lower left. Its r^-2 fall-off puts
# the source about 3500 +- 1000 px along the ray, far below the frame.
OFFFRAME = (2484.0, -1757.0)


def sources(cands, psfs):
    """Merged positions, with clipped stars recentred on their wings."""
    holes = sorted(
        ((k, *s) for k in range(6) for s in cands[k][4]), key=lambda s: -s[3]
    )
    groups = []
    for k, x, y, n in holes:
        if np.hypot(x - PROTOSTAR[0], y - PROTOSTAR[1]) < 45:
            continue
        for g in groups:
            if np.hypot(x - g["x"], y - g["y"]) < max(9, g["r"] * 0.7):
                g["size"][k] = max(n, g["size"].get(k, 0))
                break
        else:
            groups.append({"x": x, "y": y, "r": np.sqrt(n / np.pi), "size": {k: n}, "fit": []})
    for k in (2, 3, 4, 5):
        a, good = load(BANDS[k])
        v = np.where(good, a, np.nan)
        for g in groups:
            if g["size"].get(k, 0) < 700:
                g["fit"].append(centre_clipped(v, psfs[k], g["x"], g["y"]))
    pos, reach = [], []
    sharp = np.c_[cands[2][0], cands[2][1], cands[2][2]]
    for g in groups:
        near = sharp[np.hypot(*(sharp[:, :2] - (g["x"], g["y"])).T) < g["r"] + 5]
        if 2 not in g["size"] and len(near):
            # F200W is not clipped: use its position, or both of a close pair.
            for q in near[near[:, 2] > 0.1 * near[:, 2].max()]:
                pos.append(q[:2])
                reach.append(4 if len(near) > 1 else g["r"] + 5)
            continue
        f = np.array(g["fit"])
        f = f[f[:, 0] > max(0.75, f[:, 0].max() - 0.12)]
        if len(f):
            pos.append(np.median(f[:, 1:], axis=0))
            reach.append(g["r"] + 5)
    pos, reach = np.array(pos), np.array(reach)
    pts = merge(cands)
    d = np.hypot(*(pts[:, None] - pos[None]).transpose(2, 0, 1))
    pts = np.r_[pos, pts[~(d < reach).any(1)]]
    clipped = np.arange(len(pts)) < len(pos)
    keep = np.ones(len(pts), bool)
    for i, j in cKDTree(pts).query_pairs(1.5):
        keep[max(i, j)] = False
    return pts[keep], clipped[keep]


def near_corner(pts):
    d = pts - CORNER
    r = np.hypot(*d.T)
    a = np.deg2rad([121.85, 181.85, 241.85])
    side = np.abs(d[:, :1] * np.sin(a) - d[:, 1:] * np.cos(a))
    ahead = d[:, :1] * np.cos(a) + d[:, 1:] * np.sin(a) > 0
    return (r < 260) | ((r < 1600) & (ahead & (side < 32)).any(1))


def accept(pts, clipped, core, corr, noise, fitted, psfs):
    """Point sources in at least two bands. Stricter over the outflow."""
    snr = core / noise
    good = (snr > 5) & ((corr > 0.85) | (fitted & clipped))
    strict = (snr > 8) & ((corr > 0.93) | (fitted & clipped))
    broad = [0, 2, 3, 4]
    neb = np.zeros(len(pts), bool)
    for k in (3, 5):
        a, g = load(BANDS[k])
        s = cv.GaussianBlur(cv.medianBlur(fill(a, g), 5), (0, 0), 12)
        u, v = (np.clip(np.rint(q).astype(int), 0, m - 1) for q, m in zip(pts.T, (WIDTH, HEIGHT)))
        neb |= s[v, u] > np.median(s) + 1.2
    ok = np.where(neb, (strict.sum(0) >= 2) & strict[broad].any(0),
                  (good.sum(0) >= 2) & good[broad].any(0))
    ok &= np.hypot(*(pts - PROTOSTAR).T) > 60
    # The corner star's rays are full of bright streaks. Ask for four bands.
    ok &= ~near_corner(pts) | (strict.sum(0) >= 4)
    for k in (2, 4):
        ok &= ~shadowed(pts, np.nan_to_num(core[k]), psfs[k]) | clipped
    return ok, neb


# N159 constants, unchanged.
WEIGHTS = np.array([0.15, 0.15, 0.30, 0.125, 0.125, 0.15])
N159_SCALE = np.array([1, 1.0329852, 0.715063, 0.31725103, 0.2186757, 0.13882628])


def amplitude(core, wing, scale):
    """Light and tint exactly as n159.stars.catalog, for six-row arrays."""
    core, wing = np.maximum(core, 0), np.maximum(wing, 0)
    signal = (core + 1450 * wing**3 / (wing**2 + 800**2)) / np.asarray(scale)[:, None]
    light = WEIGHTS @ signal
    cool = signal[:2].mean(0)
    warm = 0.58 * signal[2] + 0.42 * signal[3:].mean(0)
    return light / 11, np.tanh(1.45 * (warm - 1.15 * cool) / (warm + 1.15 * cool + 200))


# L483 conversion: median F200W-relative colours of well-measured stars, with
# F210M's N159 factor as the anchor. F115W uses a less reddened star because
# half of this field is undetected there.
COLOUR = np.array([0.12, 0.905, 1.0, 0.665, 0.533, 0.434])
SCALE = N159_SCALE[2] * COLOUR
# The dark cloud reddens most stars. Keep the ordering at about half contrast.
TINT_GAIN, TINT_SHIFT = 0.55, 0.12
REF = (2.546, 0.398)  # radius in 17_N159_stars/spikes.csv against N159 amplitude


def soften(tint):
    return np.tanh(TINT_GAIN * (np.arctanh(np.clip(tint, -0.999, 0.999)) - TINT_SHIFT))


def corner_row(core, wing, pts):
    i = np.argmin(np.hypot(*(pts - BRIGHTEST).T))
    q = np.array(CORNER_RATIO)
    return core[:, i] * q, wing[:, i] * q


def impute(core, wing, measured):
    """Bands without data take the nearest measured band at the field colour."""
    core, wing = np.nan_to_num(core), np.nan_to_num(wing)
    for k in range(6):
        order = sorted((j for j in range(6) if j != k), key=lambda j: abs(j - k))
        todo = ~measured[k]
        for j in order:
            use = todo & measured[j]
            core[k, use] = core[j, use] * SCALE[k] / SCALE[j]
            wing[k, use] = wing[j, use] * SCALE[k] / SCALE[j]
            todo &= ~use
    return core, wing


def assemble(pts, clipped, columns, psfs):
    core, wing, corr, cover, noise, fitted = (np.array(q) for q in columns)
    core, wing = share_blends(pts, core, wing, fitted)
    ok, neb = accept(pts, clipped, core, corr, noise, fitted, psfs)
    c0, w0 = corner_row(core, wing, pts)
    valid = np.isfinite(core) & (fitted | (np.nan_to_num(cover) > 0.6))
    core, wing = impute(core, wing, valid)
    cat = {
        "pos": np.r_[pts[ok], [CORNER]],
        "core": np.nan_to_num(np.c_[core[:, ok], c0]).T.astype("f4"),
        "wing": np.nan_to_num(np.c_[wing[:, ok], w0]).T.astype("f4"),
        "measured": np.c_[valid[:, ok], np.zeros(6, bool)].T,
        "clipped": np.r_[clipped[ok], True],
        "fitted": np.c_[fitted[:, ok], np.ones(6, bool)].T,
        "corr": np.nan_to_num(np.c_[corr[:, ok], np.zeros(6)]).T.astype("f4"),
        "in_nebula": np.r_[neb[ok], False],
    }
    f, t = amplitude(cat["core"].T, cat["wing"].T, SCALE)
    cat["amplitude"], cat["tint"] = f, soften(t)
    cat["bright"] = f > 1000
    return cat


def write_bright(cat):
    f, xy = cat["amplitude"], cat["pos"]
    order = [i for i in np.argsort(-f) if cat["bright"][i]]
    with open(OUT / "bright.csv", "w") as h:
        h.write("x,y,ref,amplitude,saturated,confidence,note\n")
        for i in order:
            corner = np.allclose(xy[i], CORNER)
            h.write(
                f"{xy[i, 0]:.3f},{xy[i, 1]:.3f},{REF[0] * f[i] ** REF[1]:.1f},{f[i]:.0f},"
                f"{int(cat['clipped'][i])},{'0.9' if corner else '1.0'},"
                f"{'just outside the data edge' if corner else ''}\n"
            )
        ref = REF[0] * f[-1] ** REF[1]
        h.write(f"{OFFFRAME[0]:.0f},{OFFFRAME[1]:.0f},{ref:.0f},{f[-1]:.0f},1,0.3,"
                "off-frame estimate from the lower-right ray; +-1000 px along 61.85 deg\n")
    return len(order)


def run_measure(starless=None):
    with np.load(OUT / "candidates.npz") as d:
        pts, clipped, psfs = d["pos"], d["clipped"], d["psf"]
    with ProcessPoolExecutor(3) as ex:
        rows = list(ex.map(measure_band, [(k, pts, clipped, psfs[k], starless) for k in range(6)]))
    cat = assemble(pts, clipped, list(zip(*rows)), psfs)
    np.savez_compressed(OUT / "catalog.npz", bands=BANDS, scale=SCALE, **cat)
    return cat


def detect():
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(2) as ex:
        cands = list(ex.map(detect_band, range(6)))
    psfs = np.stack([template(k, cands[k])[0] for k in range(6)])
    pts, clipped = sources(cands, psfs)
    np.savez_compressed(OUT / "candidates.npz", pos=pts, clipped=clipped, psf=psfs)
    cat = run_measure()
    print("candidates", len(pts), "stars", len(cat["pos"]), "bright", write_bright(cat))


# Unsaturated enough at 45 px and clear of the outflow and of other spikes.
ANGLE_STARS = ((959.64, 1626.50, 60, 420), (2650.94, 923.25, 50, 260),
               (510.61, 3162.68, 45, 200), (990.31, 3699.78, 45, 200),
               (1636.62, 4319.79, 45, 200), (2839.5, 3483.6, 45, 200),
               (3042.26, 4379.23, 45, 200))


def angular_profile(v, x, y, r0, r1, theta):
    """Median of r^2 I along each direction, minus a 12 degree running floor."""
    r = np.arange(r0, r1, 1.0)[:, None]
    p = nd.map_coordinates(
        v, [y + r * np.sin(np.deg2rad(theta)), x + r * np.cos(np.deg2rad(theta))],
        order=1, cval=-999)
    p[p < -90] = np.nan
    z = np.nanmedian(p * r**2, axis=0)
    z = np.where(np.isfinite(z), z, np.nanmedian(z))
    return z - nd.median_filter(z, 121, mode="wrap")


def angles():
    """Counter-clockwise angles on the displayed image, north up, east left."""
    theta = np.arange(0, 360, 0.1)
    rows = []
    for k in (2, 3, 4):
        a, good = load(BANDS[k])
        v = np.where(good, a - cv.GaussianBlur(fill(a, good), (0, 0), 25), -999)
        for x, y, r0, r1 in ANGLE_STARS:
            z = angular_profile(v, x, y, r0, r1, theta)
            s = 1.4826 * np.median(np.abs(z))
            for kind, period, seeds in (("main", 60, range(0, 360, 60)), ("weak", 180, (90, 270))):
                for q in seeds:
                    d = (theta - q - 1.9 + 180) % 360 - 180
                    m = np.abs(d) < 3
                    top = np.argmax(np.where(m, nd.gaussian_filter1d(z, 3), -np.inf))
                    n = np.abs((theta - theta[top] + 180) % 360 - 180) < 0.8
                    w = np.clip(z[n], 0, None)
                    if z[top] < 5 * s or abs(d[top]) > 2.7:
                        continue
                    dd = (theta[n] - theta[top] + 180) % 360 - 180
                    rows.append((k, x, y, kind == "weak", q, q + 1.9 + d[top] + (dd * w).sum() / w.sum(), z[top] / s))
    t = np.array(rows, float)
    result = {}
    for weak, period, base in ((0, 60, 0), (1, 180, 90)):
        g = t[t[:, 3] == weak]
        v = (g[:, 5] - base) % period + base
        e = 1.4826 * np.median(np.abs(v - np.median(v)))
        result["weak" if weak else "main"] = [round(float(np.median(v)), 3), round(float(e), 3), len(v)]
        for q in np.unique(g[:, 4]):
            u = g[g[:, 4] == q][:, 5]
            print("weak" if weak else "main", int(q), "median", round(np.median(u), 2), "n", len(u))
    m = result["main"][0]
    result.update(primary=[m, m + 60, m + 120], weak_axis=result["weak"][0], first_axis=round(m - 60, 3),
                  n159_primary=[29.15, 89.15, 149.15], n159_weak=179.15)
    (OUT / "angles.json").write_text(json.dumps(result, indent=1) + "\n")
    print(result)


CEILING = 3.8e6
FIRST_AXIS = -58.15  # replaced by angles.json when present


def native(folder):
    lib = Path(folder) / "starfield.so"
    subprocess.run(
        ["g++", "-std=c++17", "-fopenmp", "-O3", "-march=native", "-ffast-math", "-fPIC", "-shared",
         str(Path(__file__).with_suffix(".cpp")), "-o", str(lib)], check=True)
    call = ct.CDLL(str(lib)).render
    call.restype = None
    f4, f8 = (np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS") for t in (np.float32, np.float64))
    call.argtypes = [f4, *[ct.c_int] * 4, f8, ct.c_int, f4, f4, ct.c_double, ct.c_int]
    return call


def render(points, texture, envelope, first_axis, rect=(0, 0, WIDTH, HEIGHT), threads=4):
    """Linear light and light*tint. points = top-down x, y, amplitude, tint."""
    x, y, w, h = rect
    points = np.ascontiguousarray(points, np.float64)
    texture = np.ascontiguousarray(texture, np.float32)
    envelope = np.ascontiguousarray(envelope, np.float32)
    if points.ndim != 2 or points.shape[1] != 4 or not np.isfinite(points).all():
        raise ValueError("points must be finite N x 4")
    if texture.shape != (240, 300) or envelope.shape != (300,) or min(w, h) < 1:
        raise ValueError("bad profile or canvas")
    out = np.zeros((h, w, 2), np.float32)
    with tempfile.TemporaryDirectory() as d:
        native(d)(out, w, h, x, y, points, len(points), texture, envelope, first_axis, threads)
    return out


def display(lc):
    """n159.stars.display: shared asinh stretch, highlights fade to white."""
    l, c = lc[..., 0], lc[..., 1]
    p = np.stack([l + 0.36 * c, l - 0.03 * c, l - 0.39 * c])
    light = (p[0] + 12 * p[1]) / 13
    star = np.clip(np.arcsinh(light / 15) / 5, 0, 1)
    fac = (1 - star**2) / np.maximum(light, 1e-6)
    return np.clip(star * (1 + (p - light) * fac), 0, 1)


def finish():
    with np.load(OUT / "catalog.npz") as d:
        pos, f, t = d["pos"], d["amplitude"], d["tint"]
    # N159 holds nothing brighter than CEILING. The corner star exceeds it.
    f = np.minimum(f, CEILING)
    path = OUT / "angles.json"
    first = json.loads(path.read_text())["first_axis"] if path.exists() else FIRST_AXIS
    points = np.c_[pos[:, 0], HEIGHT - 1 - pos[:, 1], f, t]
    points = points[np.argsort(points[:, 1])]
    lc = render(points, np.load(RECIPE / "texture.npy"), np.load(RECIPE / "envelope.npy"), first)
    rgb = np.empty((3, HEIGHT, WIDTH), "f4")
    for y in range(0, HEIGHT, 256):
        rgb[:, y : y + 256] = display(lc[y : y + 256])
    header = fits.getheader(GRID / "F200W.fits", "DISPLAY")
    for key in ("BUNIT", "CHECKSUM", "DATASUM", "EXTNAME", "XTENSION", "PCOUNT", "GCOUNT"):
        header.remove(key, ignore_missing=True)
    header["LAYER"], header["STRETCH"], header["ROWORDER"] = "L483_Stars", "APPLIED", "BOTTOM-UP"
    header.add_history("Synthetic star layer, N159 54F/55 PSF. Not photometry.")
    fits.PrimaryHDU(rgb[:, ::-1], header).writeto(OUT / "stars_stretched.fits", overwrite=True)
    im = np.uint8(np.clip(rgb[::-1].transpose(1, 2, 0) * 255 + 0.5, 0, 255))
    cv.imwrite(str(OUT / "preview.png"), cv.resize(im, (WIDTH // 2, HEIGHT // 2), interpolation=cv.INTER_AREA))
    print("rendered", len(points), "stars, first axis", first)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("detect", "angles", "catalog", "render"))
    p.add_argument("--starless", help="folder of starless <band>.fits")
    a = p.parse_args()
    cv.setNumThreads(2)
    if a.step == "detect":
        detect()
    elif a.step == "angles":
        angles()
    elif a.step == "catalog":
        print("stars", len(run_measure(a.starless)["pos"]))
    else:
        finish()


if __name__ == "__main__":
    main()
