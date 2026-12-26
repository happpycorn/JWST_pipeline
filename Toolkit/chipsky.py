"""Flatten the sky of a chip mosaic with a few additive terms.

A calibration with one sky constant per chip can leave more behind: a dome centred on every
chip and a gradient across one of them. This fit adds one shared dome, that one plane and
small constant changes, measured where chips overlap on the same sky, then subtracts their
weighted mean from the merged layer. No free surface touches the galaxies.

Data travel as a dictionary of cell medians: one map per chip, <chip>_uv with its detector
position, the templates `uv` and `f5`, and `clean` without compact sources.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import distance_transform_edt, map_coordinates


@dataclass(frozen=True)
class Layout:
    """The mosaic frame, its chips and the files behind them."""

    shape: tuple  # Output pixels
    chips: tuple  # Wide-field chips as pointing_chip, such as "01_4"
    tilted: str  # The only chip whose gradient the overlaps support
    turn: np.ndarray  # Turn from the registered pointing frame to the output, 2 x 2
    offset: np.ndarray  # and its offset in pixels
    layers: Path  # Folder with one FITS per chip
    rows: list  # Offset and noise of each chip layer, from the record of the combination
    groups: Path  # Folder with registration.json and run.json of each pointing
    cell: int = 20  # Output pixels per cell

    @property
    def grid(self):
        return self.shape[0] // self.cell, self.shape[1] // self.cell


def smooth(a, s, least=0.3):
    ok = np.isfinite(a)
    num, den = (
        cv2.GaussianBlur(z.astype("f4"), (0, 0), s, borderType=cv2.BORDER_CONSTANT)
        for z in (np.where(ok, a, 0), ok)
    )
    return np.where(den > least, num / np.maximum(den, 0.01), np.nan)


def cells(s, a, least=0.7):
    """Median of each cell with enough valid pixels."""
    (h, w), n = s.grid, s.cell
    b = a[: h * n, : w * n].reshape(h, n, w, n).swapaxes(1, 2).reshape(h, w, -1)
    use = np.isfinite(b).sum(2) > n * n * least
    out = np.full(s.grid, np.nan, "f4")
    out[use] = np.nanmedian(b[use], axis=1)
    return out


def closed(conf, size):
    m = cv2.morphologyEx((conf > 0.18).astype("u1"), cv2.MORPH_CLOSE, np.ones((size, size), "u1"))
    return cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]


def layer(path):
    """One chip on its cutout, with its confidence map."""
    with fits.open(path) as h:
        a, wt = h[0].data.astype("f4"), h["WHT"].data.astype("f4")
        y, x = h[0].header["YSTART"], h[0].header["XSTART"]
    conf = np.minimum(wt / np.percentile(wt[wt > 0][::7], 80), 1)
    return a, conf, np.s_[y : y + a.shape[0], x : x + a.shape[1]]


def detector(s, key, chip, wcs):
    """Detector position of each cell in units of 400 px from the chip centre."""
    p = s.groups / key
    m = np.array(json.loads((p / "registration.json").read_text())["matrix"])
    name = json.loads((p / "run.json").read_text())["inputs"][0]["name"]
    a, b = s.turn, s.offset
    y, x = np.indices(s.grid) * s.cell + (s.cell - 1) / 2
    old = np.linalg.inv(a) @ (np.stack([x.ravel(), y.ravel()]) - b[:, None])
    raw = a @ (np.linalg.inv(m[:, :2]) @ (old - m[:, 2:])) + b[:, None]
    head = fits.getheader(p / name, ("SCI", chip))
    q = WCS(head, naxis=2)
    q.sip = None
    u, v = q.wcs_world2pix(*wcs.wcs_pix2world(*raw, 0), 0)
    return ((np.stack([u, v]) - 400) / 400).reshape(2, *s.grid).astype("f4")


def measure(s, reference, far):
    """Cell maps of every chip and of the two sky templates.

    reference: mosaic of a clean band on the output frame. far: far-UV or near-UV image that
    traces young light outside the frame of the chips.
    """
    with fits.open(reference) as h:
        wcs, green = WCS(h["SCI"].header), cells(s, h["SCI"].data)
    y, x = np.indices(s.grid) * s.cell + (s.cell - 1) / 2
    ra, dec = wcs.pixel_to_world_values(x, y)
    a, head = fits.getdata(far, header=True)
    u, v = WCS(head).world_to_pixel_values(ra, dec)
    uv = smooth(map_coordinates(a.astype(float), [v, u], order=1), 2.5) * 1000
    wide = smooth(green, 2.5)
    peak = np.nan_to_num(green - wide) > 0.12
    clean = ~cv2.dilate(peak.astype("u1"), np.ones((5, 5), "u1")).astype(bool)
    data = {"uv": uv - np.nanpercentile(uv, 10), "f5": wide, "clean": clean}
    for r in s.rows:
        key, name = r["name"].rsplit("_", 1)[0], r["name"][-4:]
        a, conf, sl = layer(s.layers / (r["name"] + ".fits"))
        full = np.full(s.shape, np.nan, "f4")
        good = np.isfinite(a) & (conf > 0.4) & (closed(conf, 11) > 12)
        full[sl] = np.where(good, a - r["subtract"], np.nan)
        data[name] = cells(s, full)
        data[name + "_uv"] = detector(s, key, int(name[-1]), wcs)
    return data


def shape(s, name, pos):
    """Additive terms that vary inside a chip: shared dome, then one plane."""
    r2 = (pos**2).sum(0) - 2 / 3
    on = float(name == s.tilted)
    return np.stack([r2, pos[0] * on, pos[1] * on], -1)


def robust(a, b, rounds=25):
    w = np.ones(len(b))
    for _ in range(rounds):
        p = np.linalg.lstsq(a * w[:, None], b * w, rcond=None)[0]
        w = 1 / np.sqrt(np.maximum(1, abs(b - a @ p) / 1.5))
    return p


def pairs(s, d, keep, limit=1.5):
    """Same-sky differences of two chips, which hold no sky model at all."""
    for i, a in enumerate(s.chips):
        for b in s.chips[i + 1 :]:
            ok = np.isfinite(d[a] - d[b]) & d["clean"] & (d["f5"] < limit) & keep
            if ok.sum() >= 20:
                yield a, b, ok


def templates(d):
    return np.stack([d["uv"], d["f5"], np.ones(d["uv"].shape)], -1)


def fit_shape(s, d, keep):
    """Joint fit of template colors, chip constants, dome and plane."""
    t, eye, a, b = templates(d), np.eye(len(s.chips)), [], []
    for i, k in enumerate(s.chips):
        ok = np.isfinite(d[k]) & d["clean"] & (d["f5"] < 0.5) & (d["uv"] < 5) & keep
        one = np.repeat(eye[i : i + 1], ok.sum(), 0)
        a.append(np.hstack([t[ok], one, shape(s, k, d[k + "_uv"])[ok]]) / 0.13)
        b.append(d[k][ok] / 0.13)
    for p, q, ok in pairs(s, d, keep):
        one = np.repeat((eye[s.chips.index(p)] - eye[s.chips.index(q)])[None], ok.sum(), 0)
        form = shape(s, p, d[p + "_uv"])[ok] - shape(s, q, d[q + "_uv"])[ok]
        a.append(np.hstack([np.zeros((ok.sum(), 3)), one, form]) / 0.17)
        b.append((d[p] - d[q])[ok] / 0.17)
    n = len(s.chips)
    prior = np.hstack([np.zeros((n, 3)), eye / 0.05, np.zeros((n, 3))])
    par = robust(np.vstack([*a, prior]), np.concatenate([*b, np.zeros(n)]))
    return par[:3], par[3 + n :]


def fit_levels(s, d, keep, color, form, step=True):
    """Constants from chip medians, overlaps and the levels beside chip borders.

    Each measurement gets a systematic floor, so many cells in one corner of a chip
    cannot outvote a direct comparison with its neighbour.
    """
    sky = templates(d) @ color
    rest = {k: d[k] - shape(s, k, d[k + "_uv"]) @ form for k in s.chips}
    faint = d["clean"] & (d["f5"] < 0.5) & (d["uv"] < 5) & keep
    n = len(s.chips)
    a, b, eye = [np.eye(n) / 0.05], [np.zeros(n)], np.eye(n)
    for i, k in enumerate(s.chips):
        ok = np.isfinite(rest[k]) & faint
        if ok.sum() >= 60:
            a.append(eye[i : i + 1] / 0.05)
            b.append([np.median((rest[k] - sky)[ok]) / 0.05])
    for p, q, ok in pairs(s, d, keep):
        a.append((eye[s.chips.index(p)] - eye[s.chips.index(q)])[None] / 0.04)
        b.append([np.median((rest[p] - rest[q])[ok]) / 0.04])
    for p, q, value in borders(s, d, rest, sky, keep) if step else ():
        a.append((eye[s.chips.index(p)] - eye[s.chips.index(q)])[None] / 0.04)
        b.append([value / 0.04])
    level = robust(np.vstack(a), np.concatenate(b))
    return dict(zip(s.chips, level.tolist()))


def borders(s, d, rest, sky, keep, reach=12, limit=0.6):
    """Level step between touching chips on faint sky, both sides within 12 arcsec."""
    far = {k: distance_transform_edt(~np.isfinite(d[k])) for k in s.chips}
    use = d["clean"] & (d["f5"] < limit) & keep
    for i, p in enumerate(s.chips):
        for q in s.chips[i + 1 :]:
            if (np.isfinite(d[p] + d[q]) & use).sum() > 200:
                continue
            side = [
                np.median((rest[k] - sky)[m]) if m.sum() >= 40 else np.nan
                for k, m in (
                    (p, use & (far[p] == 0) & (far[q] < reach)),
                    (q, use & (far[q] == 0) & (far[p] < reach)),
                )
            ]
            if np.isfinite(side).all():
                yield p, q, float(side[0] - side[1])


def fit(s, d, keep=True, step=True):
    keep = np.broadcast_to(keep, d["uv"].shape)
    color, form = fit_shape(s, d, keep)
    return color, form, fit_levels(s, d, keep, color, form, step)


def surface(s, d, name, form, level):
    """Correction of one WF chip on the cell grid."""
    return (shape(s, name, d[name + "_uv"]) @ form + level[name]).astype("f4")


def weights(s):
    """Per-chip weights that the mosaic used."""
    for r in s.rows:
        _, conf, sl = layer(s.layers / (r["name"] + ".fits"))
        edge = np.maximum(1e-4, np.clip((closed(conf, 13) - 5) / 35, 0, 1) ** 2)
        yield r["name"][-4:], sl, conf * edge / r["noise"] ** 2


def enlarge(s, cell):
    n = s.cell
    m = np.array([[1 / n, 0, 0.5 / n - 0.5], [0, 1 / n, 0.5 / n - 0.5]])
    how = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    return cv2.warpAffine(cell, m, s.shape[::-1], flags=how, borderMode=cv2.BORDER_REPLICATE)


def field(s, d, form, level):
    """Weighted mean correction, its weight and the constant of each remaining chip.

    A chip outside `s.chips`, such as PC1, was matched to the light around its rim. It takes
    one constant, the median correction in a ring just outside its edge.
    """
    top, den = np.zeros(s.shape, "f4"), np.zeros(s.shape, "f4")
    maps, inner = list(weights(s)), {}
    for name, sl, w in maps:
        if name in s.chips:
            top[sl] += enlarge(s, surface(s, d, name, form, level))[sl] * w
            den[sl] += w
    wide = np.where(den > 0, top / np.maximum(den, 1e-20), np.nan)
    for name, sl, w in maps:
        if name in s.chips:
            continue
        on = np.zeros(s.shape, "u1")
        on[sl] = w > 0
        on = cv2.morphologyEx(on, cv2.MORPH_CLOSE, np.ones((13, 13), "u1"))
        away = cv2.distanceTransform(1 - on, cv2.DIST_L2, 5)
        inner[name] = float(np.nanmedian(wide[(away > 10) & (away < 40)]))
        top[sl] += inner[name] * w
        den[sl] += w
    return np.where(den > 0, top / np.maximum(den, 1e-20), 0).astype("f4"), den, inner


def correction(s, d, weight):
    """Sky to subtract from the merged layer, with a report. weight: WHT of the mosaic."""
    _, form, level = fit(s, d)
    cor, den, inner = field(s, d, form, level)
    ok = weight > 1e-3
    faint = d["clean"] & (d["f5"] < 0.5) & (d["uv"] < 5)
    # The new terms are relative. Keep the absolute level of the calibration.
    zero = float(np.nanmedian(cells(s, np.where(ok, cor, np.nan))[faint]))
    cor -= zero
    return cor, {
        "terms": dict(zip(("dome", "plane_u", "plane_v"), form.tolist())),
        "levels": level,
        "inner": inner,
        "zero": zero,
        "weight_ratio_p1_p50_p99": np.percentile(den[ok] / weight[ok], [1, 50, 99]).tolist(),
        "correction_percentiles": np.percentile(cor[ok], [0, 1, 50, 99, 100]).tolist(),
        "holdout": holdout(s, d),
    }


def folds(grid, size=14):
    y, x = np.indices(grid)
    return (y // size + x // size) % 2 == 0


def block_medians(a, use, size=7, least=15):
    y, x = np.indices(a.shape)
    key = (y // size * 1000 + x // size)[use & np.isfinite(a)]
    _, inv = np.unique(key, return_inverse=True)
    v = a[use & np.isfinite(a)]
    groups = np.split(v[np.argsort(inv, kind="stable")], np.cumsum(np.bincount(inv))[:-1])
    return np.array([np.median(g) for g in groups if len(g) >= least])


def rms(v):
    return round(float(np.sqrt(np.mean(np.square(v)))), 4) if len(v) else None


def holdout(s, d):
    """Fit on alternating 14 arcsec squares, score 7 arcsec block medians elsewhere."""
    out = {}
    mark = folds(s.grid)
    for label, keep in (("fold A", mark), ("fold B", ~mark)):
        _, form, level = fit(s, d, keep)
        cor = {k: surface(s, d, k, form, level) for k in s.chips}
        res = {}
        for p, q, ok in pairs(s, d, ~keep):
            diff, change = d[p] - d[q], cor[p] - cor[q]
            for tag, z in (("before", diff), ("after", diff - change)):
                res.setdefault(tag, []).append(block_medians(z, ok))
        out[label] = {k: rms(np.concatenate(v)) for k, v in res.items()}
        out[label]["blocks"] = int(sum(map(len, res["before"])))
        # Steps across chip borders on held-out sky. No border entered this fit.
        color, form, level = fit(s, d, keep, step=False)
        sky = templates(d) @ color
        moved = {k: d[k] - surface(s, d, k, form, level) for k in s.chips}
        for tag, z in (("before", d), ("after", moved)):
            found = {f"{p}|{q}": step for p, q, step in borders(s, d, z, sky, ~keep)}
            out[label]["border " + tag] = {k: round(v, 3) for k, v in found.items()}
            out[label]["border rms " + tag] = rms(list(found.values()))
    return out
