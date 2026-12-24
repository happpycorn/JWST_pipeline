"""Repair saturated foreground stars and split any wallpaper plane into two layers.

starless + stars equals the repaired input everywhere. Stars come from Gaia and
must show parallax or proper motion, so clusters, HII knots, both nuclei and
background galaxies stay in the starless layer. Every plane measures its own
stellar registration, core, wings and spikes, so later versions of a plane work.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import median_filter
from scipy.sparse import csr_matrix, identity
from scipy.sparse.linalg import spsolve

from scripts.ic2163_grid import catalog

ANGLES = 1440
# Spikes reach this much farther than the round wings.
SPIKE = 2.2
# Directions of the CCD columns on the wallpaper in the two WFC3 pointings, degrees.
COLUMNS = (60.2, 23.7)
# Offset and radius of the pale filter ghost beside each bright star, pixels.
GHOST_AT = (77, 57, 44)
# A galaxy beside a star, kept out of every star model: x, y, radius.
KEEP = ((301, 479, 17),)
# Cosmic-ray scars near the star group: x, y, radius. Default for the HST planes.
SPOTS = ((36, 550, 10), (46, 611, 9), (60, 710, 10))
# Bits of the change mask.
STARLESS, REPAIR, SPOT, GHOST = 1, 2, 4, 8
# How each kind of plane differs: outer radius of a star, half width of a bleed
# trail, smallest and largest core, wing level that forces the inpainting.
KINDS = {
    "hst": {"reach": 1.0, "trail": 7.5, "core": (6, 60), "limit": 12.0},
    "blue": {"reach": 0.8, "trail": 0.0, "core": (6, 60), "limit": 12.0},
    "miri": {"reach": 0.75, "trail": 0.0, "core": (9, 34), "limit": 8.0},
    "star": {"reach": 1.0, "trail": 15.0, "core": (7, 60), "limit": 12.0},
    "dust": {"reach": 0.45, "trail": 13.0, "core": (16, 34), "limit": 8.0},
}


def disc(shape, x, y, r):
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    return (xx - x) ** 2 + (yy - y) ** 2 < r * r


def blur(a, s):
    return cv2.GaussianBlur(np.asarray(a, "f4"), (0, 0), float(s))


def soft(a, ok, s):
    """Gaussian mean of the valid pixels only."""
    return blur(np.where(ok, a, 0), s) / np.maximum(blur(ok, s), 1e-4)


def mad(a):
    a = a[np.isfinite(a)]
    return 1.4826 * float(np.median(np.abs(a - np.median(a)))) if a.size else 0.0


def motion_error(g):
    """Typical Gaia DR3 proper motion error in mas/yr."""
    return np.interp(g, [15, 17, 18, 19, 20, 20.7, 21], [0.03, 0.09, 0.16, 0.33, 0.7, 1.3, 1.8])


def choose(t, faint=20.0):
    """Keep sources that move or have a parallax. Clusters and nuclei do neither."""

    def column(name):
        return np.ma.filled(np.ma.asarray(t[name].data, float), np.nan)

    g, plx = column("phot_g_mean_mag"), column("parallax_over_error")
    pm = np.hypot(column("pmra"), column("pmdec"))
    with np.errstate(invalid="ignore"):
        return (g < faint) & (np.hypot(np.maximum(plx, 0), pm / motion_error(g)) > 4.2)


def centroid(a, x, y, rad=9, sigma=2.2):
    """Windowed centroid, or None beside gaps and edges."""
    for _ in range(12):
        i, j = round(x), round(y)
        if not (rad <= i < a.shape[1] - rad and rad <= j < a.shape[0] - rad):
            return None
        s = a[j - rad : j + rad + 1, i - rad : i + rad + 1].astype(float)
        if not np.isfinite(s).all():
            return None
        v, u = np.mgrid[-rad : rad + 1, -rad : rad + 1]
        w = np.exp(-0.5 * ((u - x + i) ** 2 + (v - y + j) ** 2) / sigma**2)
        w = w * np.maximum(s - np.median(s), 0)
        if w.sum() <= 0:
            return None
        nx, ny = i + (w * u).sum() / w.sum(), j + (w * v).sum() / w.sum()
        done = abs(nx - x) + abs(ny - y) < 0.01
        x, y = nx, ny
        if done:
            break
    return x, y


def register(a, stars):
    """Place the stars on this plane: one shift and one epoch from unsaturated stars."""
    rows = []
    for s in stars:
        if 16.9 < s["g"] < 19.6:
            c = centroid(a, s["x"], s["y"])
            if c:
                rows.append((c[0] - s["x"], c[1] - s["y"], s["vx"], s["vy"]))
    if len(rows) < 6:
        return np.array([s["x"] for s in stars]), np.array([s["y"] for s in stars]), np.zeros(3)
    dx, dy, vx, vy = np.array(rows).T
    n = len(dx)
    m = np.zeros((2 * n, 3))
    m[:n, 0] = m[n:, 1] = 1
    m[:, 2] = np.r_[vx, vy]
    z, w = np.r_[dx, dy], np.ones(2 * n)
    for _ in range(25):
        q = np.linalg.lstsq(m * w[:, None], z * w, rcond=None)[0]
        w = 1 / np.sqrt(1 + ((z - m @ q) / 0.3) ** 2)
    x, y = [], []
    for s in stars:
        u, v = s["x"] + q[0] + s["vx"] * q[2], s["y"] + q[1] + s["vy"] * q[2]
        # Saturated cores have no usable centroid. The registration places them.
        c = centroid(a, u, v) if s["g"] > 17.2 else None
        if c and np.hypot(c[0] - u, c[1] - v) < 1.5:
            u, v = c
        x.append(u)
        y.append(v)
    return np.array(x), np.array(y), q


def rays(a, x, y, radii, angles=ANGLES, order=cv2.INTER_LINEAR):
    """Sample a plane on rings around a star. Rows are radii."""
    t = np.arange(angles) * 2 * np.pi / angles
    u = (x + radii[:, None] * np.cos(t)).astype("f4")
    v = (y + radii[:, None] * np.sin(t)).astype("f4")
    return cv2.remap(
        a.astype("f4"), u, v, order, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan
    )


def wide(a, x, y, limit=2.8):
    """True when a source is broader than a star, from windowed second moments."""
    i, j, n = round(x), round(y), 7
    if not (n <= i < a.shape[1] - n and n <= j < a.shape[0] - n):
        return False
    s = a[j - n : j + n + 1, i - n : i + n + 1].astype(float)
    if not np.isfinite(s).all():
        return False
    v, u = np.mgrid[-n : n + 1, -n : n + 1]
    s = s - np.median(np.r_[s[0], s[-1], s[:, 0], s[:, -1]])
    w = s * np.exp(-(u**2 + v**2) / 18)
    if w.sum() <= 0:
        return True
    cx, cy = (w * u).sum() / w.sum(), (w * v).sum() / w.sum()
    return bool((w * ((u - cx) ** 2 + (v - cy) ** 2)).sum() / w.sum() > limit**2)


def find_trails(planes, stars, columns=COLUMNS):
    """Measure bleed trails. They run both ways along the CCD columns only."""
    for s in stars:
        s["trail"] = []
    for a in planes:
        x, y, _ = register(a, stars)
        for s, u, v in zip(stars, x, y):
            if s["g"] > 17.25:
                continue
            r = np.arange(7, 140.0)
            p = rays(a, u, v, r, 720)
            wing = np.maximum(np.nanmedian(p, 1), 1e-3)
            best = None
            for angle in columns:
                ends, power = [], []
                for side in (0, 180):
                    j = round(2 * (angle + side))
                    beam = np.nanmax(np.take(p, range(j - 7, j + 8), 1, mode="wrap"), 1) / wing
                    power.append(beam[:5].max())
                    off = beam < 2.6
                    off = np.append(off[:-1] & off[1:], True)
                    ends.append(float(r[np.argmax(off)]))
                if min(power) > 1.9 and max(power) > 4:
                    if best is None or sum(power) > best[0]:
                        best = sum(power), {"angle": angle, "ends": ends}
            if best:
                s["trail"].append(best[1])
    return stars


def trail_mask(s, dx, dy, half):
    """Capsules over the recorded trails of one star, on offsets from its center."""
    m = np.zeros(dx.shape, bool)
    if half <= 0:
        return m
    for t in s["trail"]:
        c, d = np.cos(np.radians(t["angle"])), np.sin(np.radians(t["angle"]))
        along, across = dx * c + dy * d, np.abs(dy * c - dx * d)
        end = np.where(along > 0, t["ends"][0], t["ends"][1])
        # Long trails bloom wide and wobble near the core. Short ones stay thin.
        side = np.minimum(half, 6 + 0.2 * end)
        side = np.where(np.abs(along) < 0.45 * end, np.maximum(side, np.minimum(1.5 * side, 0.2 * end)), side)
        m |= (np.abs(along) < end + half) & (across < side)
    return m


def catalogue(root, header, planes=(), faint=20.0):
    """Foreground stars on the wallpaper frame, brightest first, at epoch 2016."""
    t = catalog(root)
    t = t[choose(t, faint)]
    w = WCS(header)
    ra, dec = np.asarray(t["ra"], float), np.asarray(t["dec"], float)
    pm = [np.nan_to_num(np.ma.filled(np.ma.asarray(t[c].data, float), 0)) for c in ("pmra", "pmdec")]
    x, y = w.world_to_pixel_values(ra, dec)
    u, v = w.world_to_pixel_values(
        ra + pm[0] / 3.6e6 / np.cos(np.radians(dec)), dec + pm[1] / 3.6e6
    )
    out = []
    for i in range(len(t)):
        if -40 < x[i] < header["NAXIS1"] + 40 and -40 < y[i] < header["NAXIS2"] + 40:
            out.append(
                {
                    "id": str(t["source_id"][i]),
                    "g": float(t["phot_g_mean_mag"][i]),
                    "x": float(x[i]),
                    "y": float(y[i]),
                    "vx": float(u[i] - x[i]),
                    "vy": float(v[i] - y[i]),
                }
            )
    if len(planes):
        # Clusters and knots are wider than the star images. Trailed stars skip this test.
        a = planes[-1]
        x, y, _ = register(a, out)
        out = [s for s, u, v in zip(out, x, y) if s["g"] < 17.25 or not wide(a, u, v)]
    return find_trails(planes, out)


def reach(g):
    """Outer radius in pixels at which the wings of a star vanish in the sky."""
    return float(np.clip(265 * 10 ** (-0.175 * (g - 13.8)), 18, 280))


def around(z, sigma):
    """Gaussian mean along a ring that closes on itself."""
    pad = min(int(4 * sigma) + 1, z.size)
    z = np.pad(z, pad, mode="wrap")[None]
    return cv2.GaussianBlur(z, (0, 0), float(sigma))[0, pad:-pad]


def ring_filter(p, ok, radii, sigma):
    """Mean along each ray over a quarter of the radius, then sigma samples across it."""
    width = 0.09 / np.log(radii[1] / radii[0])
    top = cv2.GaussianBlur(np.where(ok, p, 0).astype("f4"), (1, 0), sigmaX=1e-3, sigmaY=width)
    low = cv2.GaussianBlur(ok.astype("f4"), (1, 0), sigmaX=1e-3, sigmaY=width)
    low = np.stack([around(w, q) for w, q in zip(low, sigma)])
    top = np.stack([around(t, q) for t, q in zip(top, sigma)])
    return top / np.maximum(low, 0.02), low


def profile(p, ok):
    """Median over angle of the valid samples, falling outward and never negative."""
    part = ok.mean(1) > 0.12
    if not part.any():
        return np.zeros(len(p))
    q = np.array([np.median(z[k]) if u else np.nan for z, k, u in zip(p, ok, part)])
    q = np.interp(np.arange(len(p)), np.nonzero(part)[0], q[part])
    return np.minimum.accumulate(np.maximum(q, 0))


def smoothstep(z):
    z = np.clip(z, 0, 1)
    return z * z * (3 - 2 * z)


def model(a, ok, x, y, outer, trail, core=None):
    """Wings, rays and spikes of one star. Returns the polar grid and its light."""
    radii = np.geomspace(0.5, SPIKE * outer, 170)
    good = rays(ok, x, y, radii) > 0.98
    p = np.nan_to_num(rays(np.where(ok, a, 0), x, y, radii))
    t = np.arange(ANGLES) * 2 * np.pi / ANGLES
    dx, dy = radii[:, None] * np.cos(t), radii[:, None] * np.sin(t)
    good &= ~trail(dx, dy)
    # A plane under the star, from sector medians near the outer edge.
    rim = (radii > 0.72 * outer) & (radii < 1.05 * outer)
    rows = []
    for k in range(24):
        pick = np.s_[k * 60 : k * 60 + 60]
        z = p[rim][:, pick][good[rim][:, pick]]
        if z.size > 40:
            rows.append((1, np.cos(t[k * 60 + 30]), np.sin(t[k * 60 + 30]), np.median(z)))
    if 0 < len(rows) < 17:  # Beside a chip edge a tilt would swallow the wings.
        p = p - np.percentile([q[3] for q in rows], 30)
    elif rows:
        m = np.array(rows)
        w = np.ones(len(m))
        for _ in range(15):
            q = np.linalg.lstsq(m[:, :3] * w[:, None], m[:, 3] * w, rcond=None)[0]
            e = m[:, 3] - m[:, :3] @ q
            w = 1 / np.sqrt(1 + (e / max(mad(e), 1e-6)) ** 2)
        p = p - q[0] - (q[1] * dx + q[2] * dy) / (0.88 * outer)
    # A knot or neighbor on a ray is much brighter than the ray on both sides of it.
    far = radii > 12
    beam = median_filter(np.where(good, p, 0), size=(15, 1), mode="nearest")
    spread = mad((p - beam)[rim][good[rim]])
    whole = cv2.blur(good.astype("f4"), (1, 15)) > 0.99
    lone = far[:, None] & whole & (p > 1.5 * np.maximum(beam, 0) + 6 * spread)
    good &= ~(cv2.dilate(lone.astype("uint8"), np.ones((3, 3), "uint8")) > 0)
    round_ = profile(p, good)
    if core is not None:
        round_ = core(radii, round_)
    round_ = round_ * smoothstep((outer - radii) / (0.3 * outer))
    step = ANGLES / 2 / np.pi
    fine, sure = ring_filter(p, good, radii, np.maximum(0.8, np.minimum(step / radii, 60)))
    # Behind a wide trail the slow part comes from farther around the ring.
    wide, near = ring_filter(p, good, radii, np.full(len(radii), ANGLES * 9 / 360))
    far, _ = ring_filter(p, good, radii, np.full(len(radii), ANGLES * 40 / 360))
    near = smoothstep((near - 0.1) / 0.4)
    wide = near * wide + (1 - near) * far
    base = round_[:, None]
    slow = np.clip(wide - base, -0.5 * base, 0.5 * base)
    ray = fine - wide
    # A spike stays bright along its whole ray and is narrow. Ghosts and knots are not.
    share = np.where(good, ray / np.maximum(base, 1e-9), np.nan)
    inner = share[(radii > 8) & (radii < max(20, 0.5 * outer))]
    late = share[(radii > max(12, 0.25 * outer)) & (radii < max(24, 0.65 * outer))]
    spike = np.nan_to_num(np.nanmedian(inner, 0)) > 0.3
    spike |= np.nan_to_num(np.nanmedian(late, 0)) > 0.7
    spike = np.convolve(np.pad(spike, 6, mode="wrap"), np.ones(13), "same")[6:-6] > 0
    # Behind a trail only the smooth wings are known.
    ray = ray * smoothstep((sure - 0.45) / 0.45)
    cover = smoothstep((good.mean(1)[:, None] - 0.1) / 0.3)
    mid = (radii > 12) & (radii < 45) & (cover[:, 0] > 0.99) & (round_ > 0)
    lift = np.median(slow[mid] / base[mid]) if mid.any() else 0
    slow = cover * slow + (1 - cover) * lift * base
    grain = mad((p - fine)[rim][good[rim]]) / 4
    ray = ray * ray**2 / (ray**2 + (1.5 * grain) ** 2 + 1e-12)
    ray = np.clip(ray, -0.5 * base, np.where(spike, np.maximum(40 * base, 1e9), 0.6 * base))
    light = np.maximum(base + slow + ray, 0)
    # Star light falls outward. A knot on a ray cannot exceed the light inside it.
    a0, a1 = (int(round(np.log(q) / np.log(radii[1] / radii[0]))) for q in (1.2, 1.9))
    for i in range(a1 + 1, len(radii)):
        light[i] = np.minimum(light[i], 1.05 * np.median(light[i - a1 : i - a0 + 1], 0))
    if core is not None:
        inner = np.clip((radii - 7) / 5, 0, 1)[:, None]
        light = inner * light + (1 - inner) * base
    light = light * smoothstep((radii[-1] - radii) / (0.35 * radii[-1]))[:, None]
    return radii, light.astype("f4"), round_, np.nonzero(spike)[0]


def recenter(a, ok, x, y, trail):
    """Center a clipped star on the symmetry of its inner wings."""
    radii = np.arange(9, 22.0)
    t = np.arange(180) * np.pi / 90
    u, v = x, y
    for _ in range(4):
        good = rays(ok, u, v, radii, 180) > 0.98
        p = np.nan_to_num(rays(np.where(ok, a, 0), u, v, radii, 180))
        good &= ~trail(radii[:, None] * np.cos(t), radii[:, None] * np.sin(t))
        if good.mean() < 0.4:
            return x, y
        q = np.array([np.median(z[k]) if k.sum() > 20 else np.nan for z, k in zip(p, good)])
        slope = np.gradient(q)
        m = np.where(good, (p - q[:, None]) / -slope[:, None], np.nan)
        m = np.clip(m, -4, 4)
        k = np.isfinite(m) & (slope[:, None] < 0)
        e = np.stack([np.broadcast_to(np.cos(t), m.shape)[k], np.broadcast_to(np.sin(t), m.shape)[k]], 1)
        w = np.ones(len(e))
        for _ in range(8):
            d = np.linalg.lstsq(e * w[:, None], m[k] * w, rcond=None)[0]
            w = 1 / np.sqrt(1 + ((m[k] - e @ d) / 0.4) ** 2)
        u, v = u + d[0], v + d[1]
        if np.hypot(*d) < 0.03:
            break
    return (u, v) if np.hypot(u - x, v - y) < 2.5 else (x, y)


def render(radii, light, dx, dy):
    """Polar light back onto the pixel grid."""
    r = np.hypot(dx, dy)
    v = np.log(np.maximum(r, radii[0]) / radii[0]) / np.log(radii[1] / radii[0])
    u = np.mod(np.arctan2(dy, dx), 2 * np.pi) * ANGLES / 2 / np.pi
    wide = np.concatenate([light, light[:, :2]], 1)
    out = cv2.remap(
        wide, u.astype("f4"), v.astype("f4"), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    return np.where(r < radii[-1], out, 0)


def membrane(a, hole):
    """Harmonic surface through the pixels around a hole."""
    index = -np.ones(a.shape, "i4")
    n = int(hole.sum())
    index[hole] = np.arange(n)
    y, x = np.nonzero(hole)
    rows, cols, right, count = [], [], np.zeros(n), np.zeros(n)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        v, u = y + dy, x + dx
        inside = (v >= 0) & (u >= 0) & (v < a.shape[0]) & (u < a.shape[1])
        inside[inside] = np.isfinite(a[v[inside], u[inside]])
        count += inside
        i = np.arange(n)[inside]
        j = index[v[inside], u[inside]]
        rows.append(i[j >= 0])
        cols.append(j[j >= 0])
        np.add.at(right, i[j < 0], a[v[inside], u[inside]][j < 0])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    m = identity(n, format="csr").multiply(np.maximum(count, 1)[:, None])
    m = m - csr_matrix((np.ones(len(rows)), (rows, cols)), (n, n))
    out = a.copy()
    out[hole] = spsolve(m.tocsc(), right)
    return out


def inpaint(a, hole, busy, sigma=6.0):
    """Fill a hole with the level and slope around it and grain cloned from nearby."""
    seen = np.isfinite(a)
    hole = hole & seen
    if not hole.any():
        return a
    free = seen & ~busy & ~hole
    z, h, f = a, hole, free
    # Pixels that belong to other holes give no level.
    known = np.where(f, soft(z, f, 2.5), np.nan).astype("f4")
    known[h] = 0
    base = membrane(known, h)
    # Grain: the light the smooth surface misses, from the best matching neighbor patch.
    wide = soft(z, f, sigma)
    fine = np.where(f, z - wide, np.nan)
    noise = max(mad(fine), 1e-9)
    y, x = np.nonzero(h)
    level = float(np.median(base[h]))
    best, pick = np.inf, None
    size = max(np.ptp(y), np.ptp(x)) + 1
    for dist in (0.6, 0.9, 1.25, 1.6):
        for t in np.arange(0, 2 * np.pi, np.pi / 12):
            dy, dx = (round((size * dist + 6) * q) for q in (np.sin(t), np.cos(t)))
            v, u = y + dy, x + dx
            ok = (v >= 0) & (u >= 0) & (v < z.shape[0]) & (u < z.shape[1])
            if ok.mean() < 0.6:
                continue
            g = fine[v[ok], u[ok]]
            lost = 1 - np.isfinite(g).sum() / len(y)
            lumps = np.nanmean(np.abs(g) > 5 * noise) if lost < 1 else 1
            shift = abs(np.nanmedian(wide[v[ok], u[ok]]) - level) / (abs(level) + 3 * noise)
            cost = 3 * lost + 12 * lumps + shift + 0.1 * dist
            if cost < best:
                best, pick = cost, (dy, dx)
    grain = np.zeros(len(y), "f4")
    if pick:
        v, u = y + pick[0], x + pick[1]
        ok = (v >= 0) & (u >= 0) & (v < z.shape[0]) & (u < z.shape[1])
        grain[ok] = np.clip(np.nan_to_num(fine[v[ok], u[ok]]), -4 * noise, 4 * noise)
        gap = ~ok
        gap[ok] = ~np.isfinite(fine[v[ok], u[ok]])
        pool = fine[np.isfinite(fine) & (np.abs(fine) < 4 * noise)]
        if gap.any() and pool.size:
            grain[gap] = np.random.default_rng(5).choice(pool, int(gap.sum()))
    edge = np.clip(cv2.distanceTransform(h.astype("uint8"), cv2.DIST_L2, 5) / 3, 0, 1)
    fill = base[h] + grain
    out = a.copy()
    out[h] = edge[h] * fill + (1 - edge[h]) * base[h]
    return out


def template(a, ok, stars, x, y):
    """Round core of unsaturated stars in this plane, per unit light at 10 pixels."""
    radii = np.geomspace(0.5, 24, 60)
    rows = []
    for s, u, v in zip(stars, x, y):
        if not 17.25 < s["g"] < 18.4:
            continue
        p = rays(np.where(ok, a, np.nan), u, v, radii, 180)
        if not np.isfinite(p).all():
            continue
        q = np.median(p, 1)
        q -= np.median(p[-6:])
        unit = np.interp(10, radii, q)
        if unit > 0 and q[0] > 0:
            rows.append(q / unit)
    return (radii, np.median(rows, 0)) if len(rows) >= 4 else None


def split(a, stars, kind="hst", spots=()):
    """Return starless, stars, mask and notes. starless + stars is the repaired plane.

    a: linear plane on the wallpaper frame, NaN allowed. kind: a key of KINDS.
    spots: (x, y, radius) blemishes to inpaint, not stars.
    """
    opt = KINDS[kind]
    seen = np.isfinite(a)
    x, y, shift = register(a, stars)
    work = a.astype("f4").copy()
    flags = np.zeros(a.shape, "uint8")
    size = [reach(s["g"]) * opt["reach"] for s in stars]
    if kind in ("miri", "dust"):
        size = [max(r, 22) for r in size]
    mean = template(a, seen, stars, x, y) if kind in ("hst", "star", "blue") else None
    notes, light = [], np.zeros(a.shape, "f4")
    parts = {}

    def window(i, r):
        r = int(np.ceil(r)) + 2
        i0, j0 = max(0, round(x[i]) - r), max(0, round(y[i]) - r)
        i1, j1 = min(a.shape[1], round(x[i]) + r + 1), min(a.shape[0], round(y[i]) + r + 1)
        if i1 - i0 < 8 or j1 - j0 < 8:
            return None
        v, u = np.mgrid[j0:j1, i0:i1]
        return np.s_[j0:j1, i0:i1], u - x[i], v - y[i]

    tracks = np.zeros(a.shape, bool)
    for i, s in enumerate(stars):
        got = window(i, 160 if s["trail"] else 0)
        if got:
            tracks[got[0]] |= trail_mask(s, got[1], got[2], opt["trail"])
    for u, v, r in spots:
        flags[disc(a.shape, u, v, r)] |= SPOT
    # Single missing pixels in a clipped core are part of the star, not a chip gap.
    gaps = np.zeros(a.shape, bool)
    for i, s in enumerate(stars):
        got = window(i, 7) if s["g"] < 17.25 else None
        if got:
            gaps[got[0]] |= ~seen[got[0]] & (seen[got[0]].mean() > 0.7)
    if gaps.any():
        work[gaps], seen = 0, seen | gaps
        flags[gaps] |= REPAIR | STARLESS
    clear = seen & ~tracks & ~gaps
    for u, v, rad in KEEP:
        clear &= ~disc(a.shape, u, v, rad) & ((flags & SPOT) == 0)

    if kind != "dust":
        for i, s in enumerate(stars):
            got = window(i, 30) if s["g"] < 17.25 else None
            if got:
                b = got[0]
                u, v = x[i] - b[1].start, y[i] - b[0].start
                u, v = recenter(
                    work[b], clear[b], u, v, lambda p, q, s=s: trail_mask(s, p, q, opt["trail"])
                )
                x[i], y[i] = u + b[1].start, v + b[0].start

    ghosts = []
    if kind in ("hst", "star"):
        for i, s in enumerate(stars):
            # The filter ghost only shows on the dark sky of the upper-left pointing.
            if s["g"] < 16 and any(t["angle"] == COLUMNS[0] for t in s["trail"]):
                ghosts.append((x[i] + GHOST_AT[0], y[i] + GHOST_AT[1], GHOST_AT[2]))

    # Wings: bright to faint, with the neighbors already taken out. Three rounds.
    for turn in range(3):
        for i, s in enumerate(stars):
            got = window(i, SPIKE * size[i])
            if got is None:
                continue
            box, dx, dy = got
            if i in parts:
                work[box] += parts[i]
            old = parts.get(i)
            clipped, core = False, None
            if mean is not None:
                r0, t0 = mean

                def core(radii, q, s=s):
                    nonlocal clipped
                    unit = np.interp(10, radii, q)
                    want = np.maximum(np.interp(radii, r0, t0), 0) * unit
                    clipped = unit > 0 and s["g"] < 17.25 and q[1] < 0.72 * want[1]
                    if not clipped:
                        return q
                    w = np.clip((radii - 6) / 4, 0, 1)
                    w = w * w * (3 - 2 * w)
                    z = np.exp(w * np.log(q + 1e-9) + (1 - w) * np.log(want + 1e-9))
                    return np.minimum.accumulate(z)

            pads = 30
            j0, i0 = max(0, box[0].start - pads), max(0, box[1].start - pads)
            big = np.s_[j0 : box[0].stop + pads, i0 : box[1].stop + pads]
            radii, polar, ring, spikes = model(
                work[big],
                clear[big],
                x[i] - i0,
                y[i] - j0,
                size[i],
                lambda u, v, s=s: trail_mask(s, u, v, opt["trail"]),
                core,
            )
            parts[i] = render(radii, polar, dx, dy)
            work[box] -= parts[i]
            light[box] += parts[i] - (0 if old is None else old)
            if turn == 2:
                notes.append(
                    {
                        "id": s["id"],
                        "g": s["g"],
                        "x": float(x[i]),
                        "y": float(y[i]),
                        "outer": size[i],
                        "clipped": bool(clipped),
                        "light10": float(np.interp(10, radii, ring)),
                    }
                )
                # The core and bright spikes carry too much residue to trust.
                far = work[big][clear[big]]
                near = work[big] - soft(work[big], clear[big], 2)
                noise = max(mad(near[clear[big]]), 1e-4 * mad(far) + 1e-9)
                low, high = opt["core"]
                dist = np.hypot(dx, dy)
                high = min(high, max(low, 0.4 * size[i]))
                # Where a spike crosses a brighter knot, the knot stays.
                round2 = soft(work[box], clear[box], 2.5) - soft(work[box], clear[box], 10)
                knot = round2 > np.maximum(8 * mad(round2), 0.5 * parts[i])
                knot = cv2.dilate(knot.astype("uint8"), np.ones((5, 5), "uint8")) > 0
                hot = (blur(parts[i], 1) > opt["limit"] * noise) & (dist < high)
                if kind == "miri":  # Take the edge of the last diffraction ring too.
                    hot = cv2.dilate(hot.astype("uint8"), np.ones((7, 7), "uint8")) > 0
                if kind != "dust":
                    # Spikes are thin, so their residue can go at any distance.
                    thin = blur(parts[i], 1.5) - blur(parts[i], 7)
                    hot |= (thin > 0.3 * opt["limit"] * noise) & ~knot
                if kind in ("hst", "star", "blue") and s["g"] < 17.7 and len(spikes):
                    # Bent or uneven spikes leave a thin line. Take it out along the spike.
                    near_spike = np.zeros(ANGLES, bool)
                    near_spike[(spikes[:, None] + np.arange(-14, 15)) % ANGLES] = True
                    turn_ = np.mod(np.arctan2(dy, dx), 2 * np.pi) * ANGLES / 2 / np.pi
                    on = near_spike[turn_.astype(int) % ANGLES] & (dist < 1.2 * size[i])
                    ok = seen[box] & clear[box]
                    line = soft(work[box], ok, 1.2) - soft(work[box], ok, 6)
                    bad = on & ~knot & (np.abs(line) > 3 * mad(line[ok]))
                    # Knots on the spike may be real. Thin pieces that point at the star are not.
                    count, tag = cv2.connectedComponents(bad.astype("uint8"))
                    long = np.zeros(count, bool)
                    for k in range(1, count):
                        v, u = np.nonzero(tag == k)
                        if len(v) < 12:
                            continue
                        fx, fy = dx[v, u], dy[v, u]
                        c = np.array([fx.mean(), fy.mean()])
                        c /= max(np.hypot(*c), 1e-6)
                        long[k] = np.ptp(fx * c[0] + fy * c[1]) > 3 * np.ptp(fy * c[0] - fx * c[1]) + 4
                    hot |= cv2.dilate(long[tag].astype("uint8"), np.ones((5, 5), "uint8")) > 0
                for u, v, rad in KEEP:
                    hot &= ~disc(a.shape, u, v, rad)[box] | (dist < low)
                flags[box][(hot | (dist < low)) & seen[box]] |= STARLESS
                if clipped:
                    flags[box][(dist < 9) & seen[box]] |= REPAIR
    flags[tracks & seen] |= REPAIR | STARLESS
    flags[(flags & SPOT) > 0] |= REPAIR | STARLESS
    flags[~seen] = 0

    for u, v, rad in ghosts:
        i0, j0 = max(0, round(u) - 2 * rad), max(0, round(v) - 2 * rad)
        box = np.s_[j0 : round(v) + 2 * rad, i0 : round(u) + 2 * rad]
        yy, xx = np.mgrid[box]
        dist = np.hypot(xx - u, yy - v)
        ok = seen[box] & (flags[box] == 0)
        ring = ok & (dist > 1.1 * rad) & (dist < 1.6 * rad)
        if ring.sum() < 200:
            continue
        # The ghost is smooth. Leave compact sources inside it alone.
        level, z = np.median(work[box][ring]), work[box]
        noise = max(mad((z - soft(z, ok, 2))[ok]), 1e-9)
        lump = ok & (z - soft(z, ok, 5) > 12 * noise)
        lump = cv2.dilate(lump.astype("uint8"), np.ones((7, 7), "uint8")) > 0
        glow = np.maximum(soft(z, ok & ~lump, 4) - level, 0)
        glow *= smoothstep((1.15 * rad - dist) / (0.3 * rad))
        work[box] -= np.where(seen[box], glow, 0)
        flags[box][(dist < 1.15 * rad) & seen[box]] |= GHOST
    hole = (flags & (STARLESS | REPAIR | SPOT)) > 0
    _, names, stats, _ = cv2.connectedComponentsWithStats(hole.astype("uint8"), connectivity=8)
    starless = work
    for k in np.argsort(stats[1:, cv2.CC_STAT_AREA]) + 1:
        i0, j0, wide, tall = stats[k, :4]
        pad = int(1.6 * max(wide, tall) + 50)
        box = np.s_[max(0, j0 - pad) : j0 + tall + pad, max(0, i0 - pad) : i0 + wide + pad]
        mine = names[box] == k
        starless[box][mine] = inpaint(starless[box], mine, hole[box])[mine]
    starless[~seen] = np.nan
    whole = np.where((flags & (REPAIR | GHOST)) > 0, starless + light, a)
    layer = whole - starless
    return starless, layer.astype("f4"), flags, {"shift": list(map(float, shift)), "stars": notes}


def tint(shape, green, red):
    """One color per star, from its F814W to F555W light, as an RGB plane of unit luminance.

    green, red: the notes of split() for F555W and F814W. HST light per unit frequency.
    """
    luma = np.array([0.2126, 0.7152, 0.0722])
    # Linear RGB of hot, neutral and cool stars. Muted, since cores go to white anyway.
    ramp = np.array([[0.36, 0.66, 1.0], [0.98, 0.95, 0.92], [1.0, 0.76, 0.50]])
    ramp /= (ramp @ luma)[:, None]
    warm = {s["id"]: s["light10"] for s in red["stars"]}
    top, low = np.zeros((*shape, 3), "f4"), np.zeros(shape, "f4")
    for s in green["stars"]:
        if min(s["light10"], warm.get(s["id"], 0)) <= 0:
            continue
        ratio = np.log(2.16 * warm[s["id"]] / s["light10"])
        rgb = [np.interp(ratio, np.log([1.2, 1.85, 3.2]), ramp[:, k]) for k in range(3)]
        reach_ = int(SPIKE * s["outer"]) + 2
        i0, j0 = max(0, round(s["x"]) - reach_), max(0, round(s["y"]) - reach_)
        i1, j1 = round(s["x"]) + reach_, round(s["y"]) + reach_
        if i1 <= 0 or j1 <= 0 or i0 >= shape[1] or j0 >= shape[0]:
            continue
        box = np.s_[j0:j1, i0:i1]
        v, u = np.mgrid[j0 : min(j1, shape[0]), i0 : min(i1, shape[1])]
        w = s["light10"] / (1 + np.hypot(u - s["x"], v - s["y"]) ** 2 / 25) ** 1.2
        w = w.astype("f4")
        low[box] += w
        top[box] += w[..., None] * np.array(rgb, "f4")
    seen = low > 0
    top[seen] /= low[seen][:, None]
    top[~seen] = 1
    return top


def star_scale(luminance, starless):
    """Factors that turn F555W and F814W star layers into linear luminance.

    luminance: the starless STAR plane of the component step. starless: the F555W and
    F814W planes behind it. Use the whole frame, or every third pixel, never a dark crop.
    """
    unit = np.array([1 / np.nanmedian(a) for a in starless])
    mix = sum(np.nan_to_num(a) * u for a, u in zip(starless, unit))
    use = (luminance > np.percentile(luminance, 80)) & (mix > 0)
    return unit * np.median(luminance[use] / mix[use])


def star_light(layers, scale):
    """Linear star luminance from the F555W and F814W star layers.

    Stars skip the component step, whose clipped detail ratio leaves dark rings.
    """
    return sum(np.maximum(np.nan_to_num(a), 0) * k for a, k in zip(layers, scale)).astype("f4")


def screen(base, stars):
    """Put display stars (0 to 1) over a display image (0 to 1)."""
    return 1 - (1 - base) * (1 - stars)


def unscreen(full, base):
    """Star layer that screen() needs to turn base into full."""
    return np.clip((full - base) / np.maximum(1 - base, 1e-3), 0, 1)


def star_display(full, base, rgb):
    """Color the display star layer. full and base are tone-mapped luminance planes.

    Bright cores ease to white, so no channel clips and luminance stays put.
    """
    f = unscreen(full, base)[..., None]
    d = rgb - 1
    room = np.minimum(1 / np.maximum(-d.min(2), 1e-6), (1 / np.maximum(f[..., 0], 1e-6) - 1) / np.maximum(d.max(2), 1e-6))
    d = d / (1 + (1 / np.maximum(room, 1e-3)) ** 4)[..., None] ** 0.25
    return np.clip(f * (1 + d), 0, 1).astype("f4")


def save(path, planes, header, notes):
    """Write named planes on the wallpaper WCS."""
    parts = [fits.PrimaryHDU()]
    for name, data in planes.items():
        parts.append(fits.ImageHDU(data, header, name=name))
    parts[0].header["HISTORY"] = "STARLESS + STARS is the repaired input."
    parts[0].header["HISTORY"] = "MASK bits: 1 starless inpainted, 2 star repaired, 4 blemish, 8 ghost."
    fits.HDUList(parts).writeto(path, overwrite=True)
    path.with_suffix(".json").write_text(json.dumps(notes, indent=1))


def plane(path):
    """First image of a wallpaper FITS, or PATH.fits:NAME for a named one."""
    path, _, name = str(path).partition(".fits:")
    path = path if path.endswith(".fits") else path + ".fits"
    with fits.open(path) as h:
        hdu = h[name] if name else next(q for q in h if q.data is not None and q.data.ndim == 2)
        return hdu.data.astype("f4"), hdu.header.copy()


def main(root, hst, dest, items):
    cv2.setNumThreads(3)
    dest.mkdir(parents=True, exist_ok=True)
    green, head = plane(hst / "F555W.fits")
    red, _ = plane(hst / "F814W.fits")
    wcs = WCS(head).to_header()
    stars = catalogue(root, head, (green, red))
    del green, red
    (dest / "catalogue.json").write_text(json.dumps(stars, indent=1))
    for item in items:
        name, kind, path = item.split("=", 2)
        a, own = plane(path)
        spots = SPOTS if kind in ("hst", "star") else ()
        starless, layer, mask, notes = split(a, stars, kind, spots)
        out = wcs.copy()
        if "BUNIT" in own:
            out["BUNIT"] = own["BUNIT"]
        out["FILTER"] = name
        notes["source"] = str(path)
        save(dest / f"{name}.fits", {"STARLESS": starless, "STARS": layer, "MASK": mask}, out, notes)
        print(name, "changed", round(float((mask > 0).mean()) * 100, 3), "%", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("hst", type=Path, help="folder whose F555W and F814W show the bleed trails")
    p.add_argument("dest", type=Path)
    p.add_argument("items", nargs="+", help="NAME=KIND=PATH, KIND in " + ", ".join(KINDS))
    main(**vars(p.parse_args()))
