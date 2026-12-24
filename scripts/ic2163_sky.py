"""IC 2163 MIRI V5. Remove a repeated detector pattern plus a level per exposure.

Each visit is corrected with the blank-sky pattern of the seven other visits, so
no visit is fitted to its own sky and the whole mosaic is a held-out result. The
levels come from repeated sky cells. No surface is fitted on the sky. Light that
falls on the same detector rows or columns in several visits remains ambiguous.
"""

import json
import sys
import warnings
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from astropy.stats import mad_std, sigma_clip
from astropy.wcs import WCS
from PIL import Image
from scipy.ndimage import distance_transform_edt, map_coordinates

from scripts.ic2163_background import (
    BANDS,
    cells,
    cutout,
    direction,
    fit_plane,
    mad,
    mapping,
    plane,
    remap,
    smooth,
    source,
    span,
)
from scripts.ic2163_background_views import text
from scripts.ic2163_flatten import contrast

BIN = 8  # native detector pixels
CELL = 16  # reference grid pixels
SMOOTH = 1.5  # detector bins
SUPPORT = 2  # training visits per detector bin
VISIT = np.arange(48) // 6
SHAPE = (2090, 2984)
FULL = tuple(slice(0, n) for n in SHAPE)
# Generous outline of both galaxies, the outer arms and the companion on the
# right edge, in reference grid pixels. Blank sky is everything outside.
GALAXY = np.array(
    [
        [690, 2090], [720, 1700], [760, 1400], [800, 1290], [760, 1100],
        [800, 1000], [850, 900], [880, 560], [1080, 380], [1280, 100],
        [1700, 60], [2300, 60], [2600, 150], [2760, 330], [2984, 380],
        [2984, 1060], [2560, 1130], [2480, 1300], [2350, 1460], [1700, 1640],
        [1300, 1900], [1150, 2090],
    ]
)  # fmt: skip


def ridge_line(x0, y0, angle, width):
    """Unit Gaussian ridge through a point, angle in degrees from the x axis."""
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    return lambda x, y: np.exp(-0.5 * ((c * (y - y0) - s * (x - x0)) / width) ** 2)


# Remaining defects. Rows beside the galaxy, reference grid pixels.
BOXES = {
    "right_edge_above_line": np.s_[290:350, 2780:2960],
    "right_edge_below_line": np.s_[380:440, 2780:2960],
    "lower_right_patch": np.s_[1230:1490, 2830:2970],
}
# Tests on the reference grid. The last two repeat at one detector position in
# neighbouring visits, which is the hardest case for this method.
LIGHT = {
    "arc_40px": ridge_line(700, 500, 60, 40),
    "arc_90px": ridge_line(2500, 1600, -35, 90),
    "blob_120px": lambda x, y: np.exp(-0.5 * np.hypot(x - 620, y - 700) ** 2 / 120**2),
    "column_aligned_60px": ridge_line(500, 900, 90, 60),
    "row_aligned_60px": ridge_line(1500, 1650, 0, 60),
}


def solve(d, ridge=0.0, use=None, iters=12):
    """Robust d[i, k] = level[i] + common[k], ridge pulls common[k] to zero.

    Eliminates common and solves the small exposure system. Rows without data get
    NaN. With no ridge the mean common value is set to zero.
    """
    ok = np.isfinite(d) if use is None else np.isfinite(d) & use
    ridge = np.broadcast_to(np.asarray(ridge, "f8"), d.shape[1:])
    ok &= (ok.sum(0) >= 2) | (ridge > 0)
    rows = ok.any(1)
    z = np.where(ok, d, 0).astype("f8")
    w = ok.astype("f8")
    for _ in range(iters):
        tot = np.maximum(w.sum(0) + ridge, 1e-12)
        a = np.diag(w.sum(1)) - (w / tot) @ w.T
        rhs = (w * z).sum(1) - (w / tot) @ (w * z).sum(0)
        level = np.linalg.pinv(a, rcond=1e-10, hermitian=True) @ rhs
        common = (w * (z - level[:, None])).sum(0) / tot
        e = z - level[:, None] - common
        w = ok / np.hypot(1, e / max(2 * mad(e[ok]), 1e-9))
    seen = ok.any(0)
    if not ridge.any():
        mid = common[seen].mean()
        common, level = common - mid, level + mid
    common[~seen] = np.nan
    level[~rows] = np.nan
    return level, common


def fill(p, sigma=SMOOTH):
    """Normalized Gaussian smoothing, then wider kernels where support is absent."""
    ok = np.isfinite(p)
    out = np.full(p.shape, np.nan, "f4")
    for s in (sigma, 3 * sigma, 9 * sigma, 40 * sigma):
        w = cv2.GaussianBlur(ok.astype("f4"), (0, 0), s)
        v = cv2.GaussianBlur(np.where(ok, p, 0).astype("f4"), (0, 0), s)
        take = ~np.isfinite(out) & (w > (0.15 if s < 40 * sigma else 0))
        out[take] = v[take] / w[take]
    return np.nan_to_num(out)


def enlarge(p, shape=(1024, 1032)):
    return cv2.resize(p.astype("f4"), shape[::-1], interpolation=cv2.INTER_LINEAR)


def pattern(det, train, sigma=SMOOTH):
    """Detector pattern from blank bins seen by at least two training visits."""
    use = np.isin(VISIT, train)
    d, v = det[use], VISIT[use]
    n = np.sum([np.isfinite(d[v == k]).any(0) for k in np.unique(v)], axis=0)
    _, p = solve(np.where(n >= SUPPORT, d, np.nan).reshape(len(d), -1))
    p = p.reshape(det.shape[1:])
    return fill(p, sigma), n


def at(p, pos):
    """Sample a detector map in bins at native positions of sky cells."""
    return map_coordinates(
        p, (pos[::-1] - (BIN - 1) / 2) / BIN, order=1, mode="nearest"
    ).astype("f4")


def levels(sky, blank, faint, folds=None):
    """One constant per exposure. Repeated cells everywhere, zero in blank cells."""
    use = np.broadcast_to(faint if folds is None else faint & folds, sky.shape)
    return solve(sky, 2.0 * blank, use)[0]


def block(a, n, stat, least):
    h, w = (s // n for s in a.shape)
    q = a[: h * n, : w * n].reshape(h, n, w, n).swapaxes(1, 2).reshape(h, w, -1)
    enough = np.isfinite(q).mean(-1) >= least
    out = np.full((h, w), np.nan, "f4")
    out[enough] = stat(q[enough], axis=-1)
    return out


def blank_sky(root):
    """Blank mask on the reference grid from the V4 images, stars grown by 12 px."""
    ref = WCS(fits.getheader(source(root, BANDS[0], "official"), "SCI"), naxis=2)
    gal = np.zeros(SHAPE, "u1")
    cv2.fillPoly(gal, [GALAXY], 1)
    bad = gal > 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    for b in BANDS:
        a, h = fits.getdata(root / f"04_miri_flat_v4/{b}_flat.fits", header=True)
        z = remap(a.astype("f4"), mapping(ref, WCS(h), *FULL))
        ok = np.isfinite(z)
        d = smooth(z, ok, 2) - smooth(z, ok, 14)
        hit = np.nan_to_num(d) > 4 * mad(d[(gal == 0) & ok])
        bad |= cv2.dilate(hit.astype("u1"), kernel) > 0
        bad |= ~ok
    return ref, ~bad


def exposures(root, b):
    """V2 levels and V3 column offsets, in time order within each visit."""
    folder = source(root, b, "v2").parent
    level = json.loads(next(folder.glob("_bg_offsets_cache*.json")).read_text())
    col = json.loads((root / f"03_miri_columns_v3/{b}_offsets.json").read_text())
    items = sorted(level["offsets"].items())
    assert len(items) == 48 and sorted(col) == [n for n, _ in items]
    for i, (name, _) in enumerate(items):
        assert name.startswith(f"jw06553001{i // 6 + 1:03d}_")
    return [(folder / n, v, np.asarray(col[n][1], "f4")) for n, v in items]


def frame(path):
    with fits.open(path) as h:
        a = h["SCI"].data.astype("f4")
        a[h["DQ"].data != 0] = np.nan
        return a, WCS(h["SCI"].header)


def table(root, b, ref, blank):
    """Median detector bins on blank sky, and sky cells of every exposure."""
    grid = tuple(n // CELL for n in SHAPE)
    det = np.full((48, 1024 // BIN, 1032 // BIN), np.nan, "f4")
    sky = np.full((48, *grid), np.nan, "f4")
    pos = np.full((48, 2, *grid), -1, "f4")
    mid = [(np.arange(n) + 0.5) * CELL - 0.5 for n in grid]
    yy, xx = np.meshgrid(*mid, indexing="ij")
    for i, (path, level, col) in enumerate(exposures(root, b)):
        a, w = frame(path)
        a -= level + col
        m = cv2.remap(
            blank.astype("u1"),
            *mapping(w, ref, slice(0, 1024), slice(0, 1032)),
            cv2.INTER_NEAREST,
        )
        det[i] = block(np.where(m > 0, a, np.nan), BIN, np.nanmedian, 0.4)
        sl = cutout(w, ref, SHAPE)
        # Whole cells only, so every exposure is averaged on the same sky pixels.
        sl = tuple(slice(s.start // CELL * CELL, s.stop // CELL * CELL) for s in sl)
        q = tuple(slice(s.start // CELL, s.stop // CELL) for s in sl)
        sky[(i, *q)] = block(remap(a, mapping(ref, w, *sl)), CELL, np.nanmedian, 0.9)
        world = ref.pixel_to_world_values(xx[q], yy[q])
        pos[(i, slice(None), *q)] = w.world_to_pixel_values(*world)
    return det, sky, pos


def crossfit(det, sigma=SMOOTH):
    """One pattern per visit, estimated from the other seven."""
    q = [pattern(det, [k for k in range(8) if k != v], sigma) for v in range(8)]
    return tuple(np.array(a) for a in zip(*q))


def fit(det, sky, pos, blank, faint):
    """Patterns, levels, corrected sky cells and training visits per bin."""
    p, n = crossfit(det)
    r = sky - np.array([at(p[v], q) for v, q in zip(VISIT, pos)])
    return p, levels(r.reshape(48, -1), blank, faint), r, n


def coadd(r, level):
    return np.nanmean(r - level[:, None, None], 0)


def disagreement(r, level, use):
    """Spread between visit means on shared cells, robust and P90, MJy/sr."""
    e = r - level[:, None, None]
    v = np.array([np.nanmean(e[VISIT == k], 0) for k in range(8)])[:, use]
    v = v[:, np.isfinite(v).sum(0) >= 2]
    d = (v - np.nanmean(v, 0))[np.isfinite(v)]
    return {"n": len(d), "mad": mad(d), "p90_abs": float(np.percentile(abs(d), 90))}


def sky_cells(sky, blank):
    """Blank cells, faint cells usable for levels, and cell centres."""
    h, w = sky.shape[1:]
    frac = blank[: h * CELL, : w * CELL].reshape(h, CELL, w, CELL).mean((1, 3))
    first = np.nanmedian(sky, 0)
    faint = np.isfinite(first) & (first < np.nanpercentile(first, 80))
    y, x = (np.indices((h, w)) + 0.5) * CELL - 0.5
    return frac >= 0.6, faint, x, y


def study(root, b, det, sky, pos, blank):
    """Checks on sky cells. The comparison model has levels but no pattern."""
    clean, faint, x, y = sky_cells(sky, blank)
    cl, fa = clean.ravel(), faint.ravel()
    p, level, held, n = fit(det, sky, pos, cl, fa)
    visits = {}
    for v in range(8):
        rec = []
        for z in (sky[VISIT == v], held[VISIT == v]):
            z = np.where(clean, z, np.nan)
            c = np.nanmean(z - np.nanmedian(z, (1, 2), keepdims=True), 0)
            j, i = np.nonzero(np.isfinite(c))
            if len(i) < 400:
                break
            c = c[j, i]
            a = np.column_stack([i, j, np.ones(len(i))])
            rec += [span(c), span(c - a @ np.linalg.lstsq(a, c, rcond=None)[0])]
        if len(rec) == 4:
            keys = "constant", "own_plane", "pattern", "pattern_own_plane"
            visits[v + 1] = dict(zip(keys, rec))
    # Same detector position, different sky. Repeats only if instrumental.
    maps = [np.nanmean(det[VISIT == v], 0) for v in range(8)]
    maps = [
        np.where(np.isfinite(m), smooth(m, np.isfinite(m), 1.5), np.nan) for m in maps
    ]
    repeat = {}
    for i, j in ((i, j) for j in range(8) for i in range(j)):
        ok = np.isfinite(maps[i]) & np.isfinite(maps[j])
        if ok.sum() > 1200:
            r = np.corrcoef(maps[i][ok], maps[j][ok])[0, 1]
            repeat[f"{i + 1}-{j + 1}"] = float(r)
    # Galaxy overlaps never enter the pattern. Levels use the other half of them.
    train = (x // (8 * CELL) + y // (8 * CELL)) % 2 == 0
    near = cv2.dilate(clean.astype("u1"), np.ones((3, 3), "u1")) > 0
    test = faint & ~near & ~train
    overlap = {
        k: disagreement(r, levels(r.reshape(48, -1), cl, fa, train.ravel()), test)
        for k, r in (("levels", sky), ("pattern", held))
    }
    # Add faint sky-fixed light to blank sky, refit, and see how much survives.
    amp = {"F770W": 0.05, "F1130W": 0.15, "F1500W": 0.12}[b]
    m0 = coadd(held, level)
    ref = WCS(fits.getheader(source(root, BANDS[0], "official"), "SCI"), naxis=2)
    u, v = np.meshgrid(*[(np.arange(k) + 0.5) * BIN - 0.5 for k in det.shape[:0:-1]])
    where = [
        ref.world_to_pixel_values(
            *WCS(fits.getheader(path, "SCI")).pixel_to_world_values(u, v)
        )
        for path, _, _ in exposures(root, b)
    ]
    kept = {"amplitude": amp}
    for label, light in LIGHT.items():
        truth = amp * light(x, y)
        det2 = det + np.array([amp * light(*q) for q in where], "f4")
        _, lv, r, _ = fit(det2, sky + truth.astype("f4"), pos, cl, fa)
        gain = coadd(r, lv) - m0
        ok = clean & np.isfinite(gain)
        far = gain[ok & (truth < 0.05 * amp)]
        kept[label] = {
            "kept": float(np.polyfit(truth[ok], gain[ok], 1)[0]),
            "ghost_p95": float(np.percentile(abs(far - np.median(far)), 95) / amp),
        }
    report = {
        "visit_pair_pattern_correlation": repeat,
        "visits_p95_p05": visits,
        "galaxy_overlap": overlap,
        "injected": kept,
        "blank_cells_p95_p05": span(m0[clean & np.isfinite(m0)]),
    }
    return p, level, n, report


def transfer(root, b, p, level):
    """Project the native corrections with V2 weights and rejection onto V3."""
    from stdatamodels.jwst import datamodels

    v2 = fits.getdata(source(root, b, "v2")).astype("f4")
    ref = WCS(fits.getheader(source(root, b, "v2")))
    patches = []
    for visit, (path, old, _), new in zip(VISIT, exposures(root, b), level):
        a, w = frame(path)
        a -= old
        weight = np.minimum(
            distance_transform_edt(np.isfinite(a) & (a != 0)) / 15, 1
        ).astype("f4")
        sl = cutout(w, ref, v2.shape)
        with datamodels.open(str(path)) as model:
            inverse = partial(model.meta.wcs.invert, with_bounding_box=False)
            u, v = mapping(ref, w, *sl, inverse=inverse)
        c = np.array([v, u])
        patches.append(
            (
                *sl,
                map_coordinates(a, c, order=1, cval=np.nan),
                map_coordinates(weight, c, order=1, cval=0.0),
                map_coordinates(
                    enlarge(p[visit]) + np.float32(new), c, order=1, mode="nearest"
                ),
            )
        )
    delta = np.full(v2.shape, np.nan, "f4")
    error = np.full(v2.shape, np.nan, "f4")
    for i in range(0, len(v2), 80):
        j = min(len(v2), i + 80)
        active = [q for q in patches if q[0].start < j and q[0].stop > i]
        if not active:
            continue
        z = np.full((len(active), j - i, v2.shape[1]), np.nan, "f4")
        ww, dc = np.zeros_like(z), np.zeros_like(z)
        for k, (y, x, *q) in enumerate(active):
            lo, hi = max(i, y.start), min(j, y.stop)
            dst = k, slice(lo - i, hi - i), x
            for a, s in zip((z, ww, dc), q):
                a[dst] = s[lo - y.start : hi - y.start]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clip = sigma_clip(z, sigma=3, maxiters=3, axis=0, stdfunc=mad_std).mask
        ww[clip] = 0
        tot = ww.sum(0)
        ok = tot > 0
        error[i:j][ok] = np.nansum(z * ww, axis=0)[ok] / tot[ok] - v2[i:j][ok]
        delta[i:j][ok] = (dc * ww).sum(0)[ok] / tot[ok]
    replay = np.nanpercentile(abs(error), [50, 95, 99.9]).tolist()
    missing = int((np.isfinite(v2) & ~np.isfinite(delta)).sum())
    assert replay[1] < 0.001 and missing == 0
    return delta, replay


def write(root, b, out, delta, p):
    src = root / f"03_miri_columns_v3/{b}_columns.fits"
    with fits.open(src) as h:
        z, hdr = h[0].data.astype("f4"), h[0].header.copy()
        foot = h["FOOTPRINT"].data.copy()
    assert hdr["COLTRIAL"] and hdr["BUNIT"] == "MJy/sr"
    np.testing.assert_equal(foot, np.isfinite(z))
    model = np.where(foot > 0, delta, np.nan).astype("f4")
    flat = z - model
    hdr["BGTYPE"] = ("DETPAT", "Detector pattern plus exposure levels")
    hdr["BGZERO"] = ("RELATIVE", "Blank sky referenced, signed MJy/sr")
    hdr.add_history("V3 minus a detector-fixed pattern and a level per exposure.")
    hdr.add_history("Each visit uses blank sky of the other visits. See PATTERN.")
    wcs = WCS(hdr).to_header()
    wh = wcs.copy()
    wh["BUNIT"] = hdr["BUNIT"]
    wcs["MASKTYPE"] = "OBSERVED"
    ph = fits.Header({"BUNIT": hdr["BUNIT"], "PATBIN": BIN})
    fits.HDUList(
        [
            fits.PrimaryHDU(flat, hdr),
            fits.ImageHDU(model, wh, name="BG_MODEL"),
            fits.ImageHDU(foot, wcs, name="FOOTPRINT"),
            fits.ImageHDU(p.astype("f4"), ph, name="PATTERN"),
        ]
    ).writeto(out, checksum=True)
    with fits.open(out) as h:
        assert all(e.verify_checksum() == 1 and e.verify_datasum() == 1 for e in h)
        np.testing.assert_equal(np.isfinite(h[0].data), foot)
        np.testing.assert_allclose(h[0].data + h[1].data, z, rtol=2e-7, atol=2e-6)


def prepare(root, work):
    """Slow step. Cache binned exposures so the fits can be repeated quickly."""
    ref, blank = blank_sky(root)
    np.save(work / "blank", blank)
    for b in BANDS:
        det, sky, pos = table(root, b, ref, blank)
        np.savez(work / b, det=det, sky=sky, pos=pos)
        print("binned", b, flush=True)


def measure(root, out):
    """V4 and V5 through the same cells, stripe metric and arm contrasts."""
    old = json.loads((root / "04_miri_flat_v4/QA/measurements.json").read_text())
    mask = fits.getdata(root / "04_miri_flat_v4/QA/sky_mask.fits").astype(bool)
    ref = WCS(fits.getheader(source(root, BANDS[0], "official"), "SCI"), naxis=2)
    side = np.where(np.arange(SHAPE[0])[:, None] < 1000, -1.0, 1.0)
    side = np.broadcast_to(side, SHAPE)
    result = {}
    for b in BANDS:
        rec = {}
        for ver in ("v4", "v5"):
            path = root / "04_miri_flat_v4" if ver == "v4" else out
            a, h = fits.getdata(path / f"{b}_flat.fits", header=True)
            z = remap(a.astype("f4"), mapping(ref, WCS(h), *FULL))
            t = cells(z, mask, side)
            e = t[:, 3] - plane(fit_plane(t), t[:, 0], t[:, 1])
            rec[ver] = {
                "cells": len(t),
                "p95_p05": span(t[:, 3]),
                "after_plane_p95_p05": span(e),
                "median": float(np.median(t[:, 3])),
                "stripes": direction(z, mask)[0]["vertical"]["rho"],
                "boxes": {k: float(np.nanmedian(z[q])) for k, q in BOXES.items()},
                "contrast": {
                    k: contrast(z, *q) for k, q in old["spots_xy_radius"].items()
                },
            }
        rec["v4_recorded_p95_p05"] = old["bands"][b]["v4"]["p95_p05"]
        result[b] = rec
    return result


def tint(z, limit):
    """Gray below zero, white at zero, red above. Dark blue is unobserved."""
    q = np.clip(z / limit, -1, 1)[..., None]
    rgb = np.where(q < 0, 1 + q * [0.75, 0.75, 0.75], 1 - q * [0.35, 0.9, 0.88])
    rgb = np.where(np.isnan(q), [0.05, 0.08, 0.2], rgb)
    return Image.fromarray(np.uint8(255 * rgb))


def views(root, work, out):
    """Same crop, smoothing and stretch for V4 and V5, and the repeated pattern."""
    report = json.loads((out / "results.json").read_text())
    ref = WCS(fits.getheader(source(root, BANDS[0], "official"), "SCI"), naxis=2)
    limit = dict(zip(BANDS, (0.15, 0.4, 0.3)))
    board = Image.new("RGB", (1660, 1790), "#101721")
    text(board, 20, 16, "IC 2163 + NGC 2207   /   MIRI 背景，極端拉伸", 28)
    text(board, 20, 62, "V4   扣斜面", 22, "#9ed2ec")
    text(board, 840, 62, "V5   扣探測器固定圖樣與逐張常數", 22, "#9ed2ec")
    for i, b in enumerate(BANDS):
        full = []
        for k, path in enumerate((root / "04_miri_flat_v4", out)):
            a, h = fits.getdata(path / f"{b}_flat.fits", header=True)
            z = remap(a.astype("f4"), mapping(ref, WCS(h), *FULL))
            im = tint(smooth(z, np.isfinite(z), 12), limit[b])
            full.append(im.resize((1492, 1045), Image.Resampling.LANCZOS))
            tile = im.resize((800, 560), Image.Resampling.LANCZOS)
            row = 100 + 562 * i
            board.paste(tile.crop((0, 0, 800, 520)), (20 + 820 * k, row))
            r = report[b][("v4", "v5")[k]]
            label = f"{b}    168 格跨度 {r['p95_p05']:.3f}    顯示 ±{limit[b]} MJy/sr"
            text(board, 20 + 820 * k, row + 527, label, 19)
        pair = Image.new("RGB", (1492, 2110), "#101721")
        for k, im in enumerate(full):
            pair.paste(im, (0, 1065 * k))
            pair.paste("#101721", (20, 1065 * k + 12, 170, 1065 * k + 50))
            text(pair, 30, 1065 * k + 20, f"{b}  V{4 + k}", 24)
        pair.save(out / "QA" / f"{b}_v4_v5.png")
    board.save(out / "QA/background.png")
    visits = (0, 1, 4, 7)
    board = Image.new("RGB", (1500, 1010), "#101721")
    text(board, 20, 14, "同一探測器位置，不同天區。各 visit 的空白天空", 26)
    for i, b in enumerate(BANDS):
        with np.load(work / f"{b}.npz") as t:
            det = t["det"]
        maps = [np.nanmean(det[VISIT == v], 0) for v in visits]
        maps = [m - np.nanmedian(m) for m in maps]
        maps.append(fits.getdata(out / f"{b}_flat.fits", "PATTERN")[0])
        for k, m in enumerate(maps):
            z = smooth(m, np.isfinite(m), 1.5)
            z[~np.isfinite(m)] = np.nan
            im = tint(z, limit[b]).resize((258, 256), Image.Resampling.NEAREST)
            board.paste(im, (120 + 275 * k, 100 + 300 * i))
            if i == 0:
                name = f"visit {visits[k] + 1}" if k < 4 else "套用於 visit 1"
                text(board, 120 + 275 * k, 62, name, 20, "#9ed2ec")
        text(board, 16, 200 + 300 * i, b, 20)
    text(board, 20, 975, "最右欄由 visit 2 到 8 估計，沒有用到 visit 1。", 18)
    board.save(out / "QA/detector.png")


def run(root, work, out):
    out.mkdir()
    (out / "QA").mkdir()
    blank = np.load(work / "blank.npy")
    report = {}
    for b in BANDS:
        with np.load(work / f"{b}.npz") as t:
            p, level, n, report[b] = study(root, b, t["det"], t["sky"], t["pos"], blank)
        delta, replay = transfer(root, b, p, level)
        report[b]["replay_p50_p95_p999"] = replay
        report[b]["bins_with_two_training_visits"] = (n >= 2).mean((1, 2)).tolist()
        report[b]["exposure_levels"] = level.tolist()
        write(root, b, out / f"{b}_flat.fits", delta, p)
        print(b, json.dumps(report[b]["visits_p95_p05"]), flush=True)
    for b, rec in measure(root, out).items():
        report[b].update(rec)
    (out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    cv2.setNumThreads(2)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", message=".*fix.*made the change.*")
    steps = {"prepare": prepare, "run": run, "views": views}
    steps[sys.argv[1]](*map(Path, sys.argv[2:]))
