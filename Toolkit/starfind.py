"""Find point sources in several bands and measure what the star renderer needs.

Core and wing sums follow the N159 version 5.1 measurement. Clipped cores are recovered
from the wings. Positions are zero-based, bottom-up pixels of the common grid.
"""

import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from . import layers, starfield

HALF = 40  # Half size of the empirical PSF stamp.


@dataclass(frozen=True)
class Field:
    grid: Path
    bands: tuple  # Six bands, short to long, in the order of the renderer weights.
    sigma: tuple  # Matched-filter width per band, pixels.
    short: tuple  # Bands that share the sharp channel.
    long: tuple
    sharp: str  # Sharp band with the fewest clipped stars.
    broad: tuple  # One of these must confirm a star.
    cloud: tuple  # Bands that show where the bright cloud is.
    clean: tuple  # Bands used to drop diffraction peaks.
    scale: tuple  # Core sum of a neutral star relative to the N159 scale.
    centre: tuple  # A bright knot that is not a star.
    tint_gain: float = 1.0
    tint_shift: float = 0.0
    ref: tuple = (2.546, 0.398)  # Fit radius against amplitude, from N159 trial 17.
    unit: float = 1e6 / 65535  # From MJy/sr to the units of the N159 measurements.
    # Optional star just outside the data: at, like, ratio per band, rays in degrees.
    edge_star: dict = field(default_factory=dict)

    def index(self, bands):
        return [self.bands.index(b) for b in bands]


def read(t, band, folder=None):
    a, good, _ = layers.read((folder or t.grid) / f"{band}.fits")
    return a, good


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
            a,
            m,
            (2 * half + 1,) * 2,
            flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
            borderMode=cv.BORDER_CONSTANT,
            borderValue=float("nan"),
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


def detect_band(t, k):
    cv.setNumThreads(1)
    a, good = read(t, t.bands[k])
    b = fill(a, good)
    s = t.sigma[k]
    d = cv.GaussianBlur(b, (0, 0), s) - cv.GaussianBlur(b, (0, 0), 2.6 * s)
    near = cv.erode(good.astype("u1"), np.ones((3, 3), "u1")) > 0
    noise = blockstat(d, near)
    snr = np.where(near, d / noise, 0).astype("f4")
    peak = (snr > 6) & (snr == cv.dilate(snr, np.ones((5, 5), "u1")))
    y, x = np.nonzero(peak)
    keep = (x > 2) & (y > 2) & (x < a.shape[1] - 3) & (y < a.shape[0] - 3)
    x, y = x[keep], y[keep]
    c, e, w = d[y, x], d[y, x + 1], d[y, x - 1]
    n, q = d[y + 1, x], d[y - 1, x]
    fx = np.clip(0.5 * (e - w) / np.maximum(2 * c - e - w, 1e-9), -0.5, 0.5)
    fy = np.clip(0.5 * (n - q) / np.maximum(2 * c - n - q, 1e-9), -0.5, 0.5)
    whole = nd.binary_fill_holes(
        cv.morphologyEx(good.astype("u1"), cv.MORPH_CLOSE, np.ones((9, 9), "u1")) > 0
    )
    inner = cv.erode(whole.astype("u1"), np.ones((9, 9), "u1"), borderValue=0) > 0
    sat = saturated(a, good, inner)
    return x + fx, y + fy, c, snr[y, x], sat


def template(field, k, cand, limit=90):
    """Median empirical PSF from bright, unsaturated and isolated stars."""
    a, good = read(field, field.bands[k])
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
        if min(x[i], y[i], a.shape[1] - x[i], a.shape[0] - y[i]) < HALF + 5:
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
    m = r <= rmax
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


def merge(t, cands, tol=2.5):
    """Union of the per-band positions, weighted by detection strength.

    Short-wave positions go first: they split pairs that blend in the long
    channel. A long-wave peak only adds a star where none is within reach.
    """
    out = np.empty((0, 2))
    for group, reach in ((t.index(t.short), tol), (t.index(t.long), 3.6)):
        p = np.concatenate(
            [np.c_[c[0], c[1], np.minimum(c[3], 300)] for c in (cands[k] for k in group)]
        )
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


def measure(v, p, x, y, unit):
    """Core and wing on 17 x 17 stamps, wing above the local background.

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
            warnings.simplefilter("ignore", RuntimeWarning)
            w = np.nanmedian(t[:, outer], axis=1)
            sky = np.nanmedian(t[:, ring], axis=1)
        c, _, _ = similarity(t, q, rr, 6)
        tight, _, _ = similarity(t, q, rr, 2.5)
        c = np.where(paired[j] & (tight > 0.95), tight, c)
        core[j] = np.nansum((t - w[:, None, None]) * weight, axis=(1, 2)) * unit
        wing[j] = (w - sky) * unit
        corr[j] = c
        cover[j] = np.isfinite(t[:, rr < 4]).mean(1)
    return core, wing, corr, cover


def measure_band(args):
    """All catalogue columns for one band. Optional starless subtraction."""
    field, k, pts, clipped, p, starless = args
    cv.setNumThreads(1)
    a, good = read(field, field.bands[k])
    if starless:
        a = a - read(field, field.bands[k], starless)[0]
    v = np.where(good, a, np.nan)
    x, y = pts.T
    core, wing, corr, cover = measure(v, p, x, y, field.unit)
    noise = np.full(len(x), np.nan, "f4")
    d = blockstat(v - cv.GaussianBlur(fill(a, good), (0, 0), 3), good)
    u, w = (
        np.clip(np.rint(q).astype(int), 0, m - 1) for q, m in ((x, a.shape[1]), (y, a.shape[0]))
    )
    noise[:] = d[w, u] * field.unit * np.sqrt(np.pi * 12.6)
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
            core[i], wing[i], fitted[i] = s * psf_core * field.unit, s * psf_wing * field.unit, True
    return core, wing, corr, cover, noise, fitted


def share_blends(t, pts, core, wing, fitted):
    """Clipped partners were each fitted with the total. Split it as in the sharp band."""
    core, wing = core.copy(), wing.copy()
    total = np.nan_to_num(core[t.bands.index(t.sharp)]).clip(0)
    share = np.ones(len(pts))
    for i, j in cKDTree(pts).query_pairs(8):
        s = total[i] + total[j]
        if s > 0:
            share[i], share[j] = min(share[i], total[i] / s), min(share[j], total[j] / s)
    for k in t.index(t.long):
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


def sources(t, cands, psfs):
    """Merged positions, with clipped stars recentred on their wings."""
    holes = sorted(((k, *s) for k in range(len(t.bands)) for s in cands[k][4]), key=lambda s: -s[3])
    groups = []
    for k, x, y, n in holes:
        if np.hypot(x - t.centre[0], y - t.centre[1]) < 45:
            continue
        for g in groups:
            if np.hypot(x - g["x"], y - g["y"]) < max(9, g["r"] * 0.7):
                g["size"][k] = max(n, g["size"].get(k, 0))
                break
        else:
            groups.append({"x": x, "y": y, "r": np.sqrt(n / np.pi), "size": {k: n}, "fit": []})
    sharp_band = t.bands.index(t.sharp)
    for k in (sharp_band, *t.index(t.long)):
        a, good = read(t, t.bands[k])
        v = np.where(good, a, np.nan)
        for g in groups:
            if g["size"].get(k, 0) < 700:
                g["fit"].append(centre_clipped(v, psfs[k], g["x"], g["y"]))
    pos, reach = [], []
    sharp = np.c_[*cands[sharp_band][:3]]
    for g in groups:
        near = sharp[np.hypot(*(sharp[:, :2] - (g["x"], g["y"])).T) < g["r"] + 5]
        if sharp_band not in g["size"] and len(near):
            # The sharp band is not clipped: use its position, or both of a close pair.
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
    pts = merge(t, cands)
    d = np.hypot(*(pts[:, None] - pos[None]).transpose(2, 0, 1))
    pts = np.r_[pos, pts[~(d < reach).any(1)]]
    clipped = np.arange(len(pts)) < len(pos)
    keep = np.ones(len(pts), bool)
    for i, j in cKDTree(pts).query_pairs(1.5):
        keep[max(i, j)] = False
    return pts[keep], clipped[keep]


def near_edge_star(t, pts):
    """Around the star outside the data edge and along its rays."""
    d = pts - t.edge_star["at"]
    r = np.hypot(*d.T)
    a = np.deg2rad(t.edge_star["rays"])
    side = np.abs(d[:, :1] * np.sin(a) - d[:, 1:] * np.cos(a))
    ahead = d[:, :1] * np.cos(a) + d[:, 1:] * np.sin(a) > 0
    return (r < 260) | ((r < 1600) & (ahead & (side < 32)).any(1))


def accept(t, pts, clipped, core, corr, noise, fitted, psfs):
    """Point sources in at least two bands. Stricter over bright cloud."""
    snr = core / noise
    good = (snr > 5) & ((corr > 0.85) | (fitted & clipped))
    strict = (snr > 8) & ((corr > 0.93) | (fitted & clipped))
    broad = t.index(t.broad)
    neb = np.zeros(len(pts), bool)
    for k in t.index(t.cloud):
        a, g = read(t, t.bands[k])
        s = cv.GaussianBlur(cv.medianBlur(fill(a, g), 5), (0, 0), 12)
        u, v = (np.clip(np.rint(q).astype(int), 0, m - 1) for q, m in zip(pts.T, a.shape[::-1]))
        neb |= s[v, u] > np.median(s) + 1.2
    ok = np.where(
        neb, (strict.sum(0) >= 2) & strict[broad].any(0), (good.sum(0) >= 2) & good[broad].any(0)
    )
    ok &= np.hypot(*(pts - t.centre).T) > 60
    if t.edge_star:  # Its rays are full of bright streaks. Ask for four bands.
        ok &= ~near_edge_star(t, pts) | (strict.sum(0) >= 4)
    for k in t.index(t.clean):
        ok &= ~shadowed(pts, np.nan_to_num(core[k]), psfs[k]) | clipped
    return ok, neb


def soften(t, tint):
    """A dark cloud reddens most stars. Keep their order at lower contrast."""
    return np.tanh(t.tint_gain * (np.arctanh(np.clip(tint, -0.999, 0.999)) - t.tint_shift))


def impute(t, core, wing, measured):
    """Bands without data take the nearest measured band at the field colour."""
    core, wing = np.nan_to_num(core), np.nan_to_num(wing)
    for k in range(len(t.bands)):
        order = sorted((j for j in range(len(t.bands)) if j != k), key=lambda j: abs(j - k))
        todo = ~measured[k]
        for j in order:
            use = todo & measured[j]
            core[k, use] = core[j, use] * t.scale[k] / t.scale[j]
            wing[k, use] = wing[j, use] * t.scale[k] / t.scale[j]
            todo &= ~use
    return core, wing


def assemble(t, pts, clipped, columns, psfs):
    core, wing, corr, cover, noise, fitted = (np.array(q) for q in columns)
    core, wing = share_blends(t, pts, core, wing, fitted)
    ok, cloud = accept(t, pts, clipped, core, corr, noise, fitted, psfs)
    if t.edge_star:
        # Its spikes were compared with those of a bright star at the same radii.
        i = np.argmin(np.hypot(*(pts - t.edge_star["like"]).T))
        ratio = np.array(t.edge_star["ratio"])
        c0, w0 = core[:, i] * ratio, wing[:, i] * ratio
    valid = np.isfinite(core) & (fitted | (np.nan_to_num(cover) > 0.6))
    core, wing = impute(t, core, wing, valid)
    cat = {
        "pos": pts[ok],
        "core": np.nan_to_num(core[:, ok]).T.astype("f4"),
        "wing": np.nan_to_num(wing[:, ok]).T.astype("f4"),
        "measured": valid[:, ok].T,
        "clipped": clipped[ok],
        "fitted": fitted[:, ok].T,
        "corr": np.nan_to_num(corr[:, ok]).T.astype("f4"),
        "in_nebula": cloud[ok],
    }
    if t.edge_star:
        n = len(t.bands)
        extra = {
            "pos": t.edge_star["at"],
            "core": np.nan_to_num(c0).astype("f4"),
            "wing": np.nan_to_num(w0).astype("f4"),
            "measured": np.zeros(n, bool),
            "clipped": True,
            "fitted": np.ones(n, bool),
            "corr": np.zeros(n, "f4"),
            "in_nebula": False,
        }
        cat = {k: np.concatenate([v, np.array([extra[k]], v.dtype)]) for k, v in cat.items()}
    light, tint = starfield.amplitude(cat["core"], cat["wing"], np.asarray(t.scale))
    cat["amplitude"], cat["tint"] = light, soften(t, tint)
    cat["bright"] = light > 1000
    return cat


def write_bright(t, cat, path):
    """The list that starfit subtracts, brightest first. The edge star has 1 in column 4."""
    light, xy = cat["amplitude"], cat["pos"]
    order = [i for i in np.argsort(-light) if cat["bright"][i]]
    with open(path, "w") as h:
        h.write("# x,y,ref,off_mosaic\n")
        for i in order:
            ref = t.ref[0] * light[i] ** t.ref[1]
            outside = bool(t.edge_star) and np.allclose(xy[i], t.edge_star["at"])
            h.write(f"{xy[i, 0]:.3f},{xy[i, 1]:.3f},{ref:.1f},{int(outside)}\n")
    return len(order)


def catalog(t, out, starless=None):
    """Measure every candidate in every band and keep the point sources."""
    with np.load(out / "candidates.npz") as d:
        pts, clipped, psfs = d["pos"], d["clipped"], d["psf"]
    jobs = [(t, k, pts, clipped, psfs[k], starless) for k in range(len(t.bands))]
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(measure_band, jobs))
    cat = assemble(t, pts, clipped, list(zip(*rows)), psfs)
    np.savez_compressed(out / "catalog.npz", bands=t.bands, scale=t.scale, **cat)
    return cat


def detect(t, out):
    """Find stars in every band, then write candidates, catalog and the bright list."""
    out.mkdir(parents=True, exist_ok=True)
    n = len(t.bands)
    with ProcessPoolExecutor(2) as pool:
        cands = list(pool.map(detect_band, [t] * n, range(n)))
    psfs = np.stack([template(t, k, cands[k])[0] for k in range(n)])
    pts, clipped = sources(t, cands, psfs)
    np.savez_compressed(out / "candidates.npz", pos=pts, clipped=clipped, psf=psfs)
    cat = catalog(t, out)
    bright = write_bright(t, cat, out / "bright.csv")
    print("candidates", len(pts), "stars", len(cat["pos"]), "bright", bright)


def angular_profile(v, x, y, r0, r1, theta):
    """Median of r^2 I along each direction, minus a 12 degree running floor."""
    r = np.arange(r0, r1, 1.0)[:, None]
    p = nd.map_coordinates(
        v,
        [y + r * np.sin(np.deg2rad(theta)), x + r * np.cos(np.deg2rad(theta))],
        order=1,
        cval=-999,
    )
    p[p < -90] = np.nan
    z = np.nanmedian(p * r**2, axis=0)
    z = np.where(np.isfinite(z), z, np.nanmedian(z))
    return z - nd.median_filter(z, 121, mode="wrap")


def spike_angles(t, stars, bands, expected=1.9):
    """Anticlockwise spike angles on the displayed image from isolated bright stars."""
    theta = np.arange(0, 360, 0.1)
    rows = []
    for band in bands:
        a, good = read(t, band)
        v = np.where(good, a - cv.GaussianBlur(fill(a, good), (0, 0), 25), -999)
        for x, y, r0, r1 in stars:
            z = angular_profile(v, x, y, r0, r1, theta)
            s = 1.4826 * np.median(np.abs(z))
            for kind, period, seeds in (("main", 60, range(0, 360, 60)), ("weak", 180, (90, 270))):
                for q in seeds:
                    d = (theta - q - expected + 180) % 360 - 180
                    m = np.abs(d) < 3
                    top = np.argmax(np.where(m, nd.gaussian_filter1d(z, 3), -np.inf))
                    n = np.abs((theta - theta[top] + 180) % 360 - 180) < 0.8
                    w = np.clip(z[n], 0, None)
                    if z[top] < 5 * s or abs(d[top]) > 2.7:
                        continue
                    dd = (theta[n] - theta[top] + 180) % 360 - 180
                    rows.append(
                        (
                            x,
                            y,
                            kind == "weak",
                            q,
                            q + expected + d[top] + (dd * w).sum() / w.sum(),
                            z[top] / s,
                        )
                    )
    table = np.array(rows, float)
    result = {}
    for weak, period, base in ((0, 60, 0), (1, 180, 90)):
        g = table[table[:, 2] == weak]
        v = (g[:, 4] - base) % period + base
        e = 1.4826 * np.median(np.abs(v - np.median(v)))
        result["weak" if weak else "main"] = [
            round(float(np.median(v)), 3),
            round(float(e), 3),
            len(v),
        ]
        for q in np.unique(g[:, 3]):
            u = g[g[:, 3] == q][:, 4]
            print("weak" if weak else "main", int(q), "median", round(np.median(u), 2), "n", len(u))
    return {**result, "first_axis": round(result["main"][0] - 60, 3)}
