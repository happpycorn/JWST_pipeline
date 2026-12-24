"""Flatten the WFPC2 F336W sky on the wallpaper frame with a few additive terms.

The V8 calibration gives each chip one sky constant. Same-sky overlaps show more:
a dome centred on every WF chip and a gradient across WF4 of pointing 01. This fit
adds one shared dome, that one plane and small constant changes, then subtracts their
weighted mean from the merged layer. No free surface touches the galaxies.

Run from the repository root:
  python -m scripts.ic2163_f336_sky "$ROOT" /home/corn/HST/outputs "$OUT"
"""

import argparse
import json
import warnings
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from scipy.ndimage import distance_transform_edt, map_coordinates

N = 20  # Output pixels per cell, 1 arcsec.
SHAPE = (2812, 5000)
GRID = (SHAPE[0] // N, SHAPE[1] // N)
TILT, CENTER = 8.0, (2530.0, 1005.0)  # From v12_wide.py in the HST repository.
TILTED = "01_4"  # The only chip whose gradient the overlaps support.
WF = [f"{p}_{c}" for p in ("01", "02", "03") for c in (2, 3, 4)]


def placement():
    t = np.radians(TILT)
    a = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    return a, (np.array(SHAPE[::-1]) - 1) / 2 - a @ np.array(CENTER)


def smooth(a, s, least=0.3):
    ok = np.isfinite(a)
    num, den = (
        cv2.GaussianBlur(z.astype("f4"), (0, 0), s, borderType=cv2.BORDER_CONSTANT)
        for z in (np.where(ok, a, 0), ok)
    )
    return np.where(den > least, num / np.maximum(den, 0.01), np.nan)


def cells(a, least=0.7):
    """Median of each 20 x 20 cell with enough valid pixels."""
    h, w = GRID
    b = a[: h * N, : w * N].reshape(h, N, w, N).swapaxes(1, 2).reshape(h, w, -1)
    use = np.isfinite(b).sum(2) > N * N * least
    out = np.full(GRID, np.nan, "f4")
    out[use] = np.nanmedian(b[use], axis=1)
    return out


def closed(conf, size):
    m = cv2.morphologyEx(
        (conf > 0.18).astype("u1"), cv2.MORPH_CLOSE, np.ones((size, size), "u1")
    )
    return cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]


def layer(path):
    """One chip on its cutout, with the confidence map of v6_measure.py."""
    with fits.open(path) as h:
        a, wt = h[0].data.astype("f4"), h["WHT"].data.astype("f4")
        y, x = h[0].header["YSTART"], h[0].header["XSTART"]
    conf = np.minimum(wt / np.percentile(wt[wt > 0][::7], 80), 1)
    return a, conf, np.s_[y : y + a.shape[0], x : x + a.shape[1]]


def detector(hst, key, chip, wcs):
    """Detector position of each cell in units of 400 px from the chip centre."""
    p = hst / "v6/groups" / key
    m = np.array(json.loads((p / "registration.json").read_text())["matrix"])
    name = json.loads((p / "run.json").read_text())["inputs"][0]["name"]
    a, b = placement()
    y, x = np.indices(GRID) * N + (N - 1) / 2
    old = np.linalg.inv(a) @ (np.stack([x.ravel(), y.ravel()]) - b[:, None])
    raw = a @ (np.linalg.inv(m[:, :2]) @ (old - m[:, 2:])) + b[:, None]
    head = fits.getheader(p / name, ("SCI", chip))
    q = WCS(head, naxis=2)
    q.sip = None
    u, v = q.wcs_world2pix(*wcs.wcs_pix2world(*raw, 0), 0)
    return ((np.stack([u, v]) - 400) / 400).reshape(2, *GRID).astype("f4")


def measure(hst, band):
    rows = json.loads((hst / f"v12/matched205/{band}.json").read_text())["layers"]
    with fits.open(hst / "v12/matched205/F555W.fits") as h:
        wcs, green = WCS(h["SCI"].header), cells(h["SCI"].data)
    y, x = np.indices(GRID) * N + (N - 1) / 2
    ra, dec = wcs.pixel_to_world_values(x, y)
    a, head = fits.getdata(hst / "v8/NUV_all.fits", header=True)
    u, v = WCS(head).world_to_pixel_values(ra, dec)
    uv = smooth(map_coordinates(a.astype(float), [v, u], order=1), 2.5) * 1000
    wide = smooth(green, 2.5)
    peak = np.nan_to_num(green - wide) > 0.12
    clean = ~cv2.dilate(peak.astype("u1"), np.ones((5, 5), "u1")).astype(bool)
    data = {"uv": uv - np.nanpercentile(uv, 10), "f5": wide, "clean": clean}
    for r in rows:
        key, name = r["name"].rsplit("_", 1)[0], r["name"][-4:]
        a, conf, sl = layer(hst / "v12/layers" / (r["name"] + ".fits"))
        full = np.full(SHAPE, np.nan, "f4")
        good = np.isfinite(a) & (conf > 0.4) & (closed(conf, 11) > 12)
        full[sl] = np.where(good, a - r["subtract"], np.nan)
        data[name] = cells(full)
        data[name + "_uv"] = detector(hst, key, int(name[-1]), wcs)
    return data, rows


def shape(name, pos):
    """Additive terms that vary inside a chip: shared dome, then one plane."""
    r2 = (pos**2).sum(0) - 2 / 3
    on = float(name == TILTED)
    return np.stack([r2, pos[0] * on, pos[1] * on], -1)


def robust(a, b, rounds=25):
    w = np.ones(len(b))
    for _ in range(rounds):
        p = np.linalg.lstsq(a * w[:, None], b * w, rcond=None)[0]
        w = 1 / np.sqrt(np.maximum(1, abs(b - a @ p) / 1.5))
    return p


def pairs(d, keep, limit=1.5):
    """Same-sky differences of two chips, which hold no sky model at all."""
    for i, a in enumerate(WF):
        for b in WF[i + 1 :]:
            ok = np.isfinite(d[a] - d[b]) & d["clean"] & (d["f5"] < limit) & keep
            if ok.sum() >= 20:
                yield a, b, ok


def templates(d):
    return np.stack([d["uv"], d["f5"], np.ones(GRID)], -1)


def fit_shape(d, keep):
    """Joint fit of template colors, chip constants, dome and plane."""
    t, eye, a, b = templates(d), np.eye(len(WF)), [], []
    for i, k in enumerate(WF):
        ok = np.isfinite(d[k]) & d["clean"] & (d["f5"] < 0.5) & (d["uv"] < 5) & keep
        one = np.repeat(eye[i : i + 1], ok.sum(), 0)
        a.append(np.hstack([t[ok], one, shape(k, d[k + "_uv"])[ok]]) / 0.13)
        b.append(d[k][ok] / 0.13)
    for p, q, ok in pairs(d, keep):
        one = np.repeat((eye[WF.index(p)] - eye[WF.index(q)])[None], ok.sum(), 0)
        s = shape(p, d[p + "_uv"])[ok] - shape(q, d[q + "_uv"])[ok]
        a.append(np.hstack([np.zeros((ok.sum(), 3)), one, s]) / 0.17)
        b.append((d[p] - d[q])[ok] / 0.17)
    prior = np.hstack([np.zeros((9, 3)), eye / 0.05, np.zeros((9, 3))])
    par = robust(np.vstack([*a, prior]), np.concatenate([*b, np.zeros(9)]))
    return par[:3], par[12:]


def fit_levels(d, keep, color, form, step=True):
    """Constants from chip medians, overlaps and the levels beside chip borders.

    Each measurement gets a systematic floor, so many cells in one corner of a chip
    cannot outvote a direct comparison with its neighbour.
    """
    sky = templates(d) @ color
    rest = {k: d[k] - shape(k, d[k + "_uv"]) @ form for k in WF}
    faint = d["clean"] & (d["f5"] < 0.5) & (d["uv"] < 5) & keep
    a, b, eye = [np.eye(9) / 0.05], [np.zeros(9)], np.eye(9)
    for i, k in enumerate(WF):
        ok = np.isfinite(rest[k]) & faint
        if ok.sum() >= 60:
            a.append(eye[i : i + 1] / 0.05)
            b.append([np.median((rest[k] - sky)[ok]) / 0.05])
    for p, q, ok in pairs(d, keep):
        a.append((eye[WF.index(p)] - eye[WF.index(q)])[None] / 0.04)
        b.append([np.median((rest[p] - rest[q])[ok]) / 0.04])
    for p, q, value in borders(d, rest, sky, keep) if step else ():
        a.append((eye[WF.index(p)] - eye[WF.index(q)])[None] / 0.04)
        b.append([value / 0.04])
    level = robust(np.vstack(a), np.concatenate(b))
    return dict(zip(WF, level.tolist()))


def borders(d, rest, sky, keep, reach=12, limit=0.6):
    """Level step between touching chips on faint sky, both sides within 12 arcsec."""
    far = {k: distance_transform_edt(~np.isfinite(d[k])) for k in WF}
    use = d["clean"] & (d["f5"] < limit) & keep
    for i, p in enumerate(WF):
        for q in WF[i + 1 :]:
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


def fit(d, keep=True, step=True):
    keep = np.broadcast_to(keep, GRID)
    color, form = fit_shape(d, keep)
    return color, form, fit_levels(d, keep, color, form, step)


def surface(d, name, form, level):
    """Correction of one WF chip on the cell grid."""
    return (shape(name, d[name + "_uv"]) @ form + level[name]).astype("f4")


def weights(hst, rows):
    """Per-chip weights of the V8 and wallpaper mosaics, from v6_combine.py."""
    for r in rows:
        _, conf, sl = layer(hst / "v12/layers" / (r["name"] + ".fits"))
        edge = np.maximum(1e-4, np.clip((closed(conf, 13) - 5) / 35, 0, 1) ** 2)
        yield r["name"][-4:], sl, conf * edge / r["noise"] ** 2


def enlarge(cell):
    m = np.array([[1 / N, 0, 0.5 / N - 0.5], [0, 1 / N, 0.5 / N - 0.5]])
    how = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    return cv2.warpAffine(
        cell, m, SHAPE[::-1], flags=how, borderMode=cv2.BORDER_REPLICATE
    )


def field(d, hst, rows, form, level):
    """Weighted mean correction. V10 matched each PC1 rim to the WF light around it,

    so PC1 takes one constant, the median correction in a ring just outside its edge.
    """
    top, den = np.zeros(SHAPE, "f4"), np.zeros(SHAPE, "f4")
    maps, inner = list(weights(hst, rows)), {}
    for name, sl, w in maps:
        if name in WF:
            top[sl] += enlarge(surface(d, name, form, level))[sl] * w
            den[sl] += w
    wide = np.where(den > 0, top / np.maximum(den, 1e-20), np.nan)
    for name, sl, w in maps:
        if name in WF:
            continue
        on = np.zeros(SHAPE, "u1")
        on[sl] = w > 0
        on = cv2.morphologyEx(on, cv2.MORPH_CLOSE, np.ones((13, 13), "u1"))
        away = cv2.distanceTransform(1 - on, cv2.DIST_L2, 5)
        inner[name] = float(np.nanmedian(wide[(away > 10) & (away < 40)]))
        top[sl] += inner[name] * w
        den[sl] += w
    return np.where(den > 0, top / np.maximum(den, 1e-20), 0).astype("f4"), den, inner


def folds(size=14):
    y, x = np.indices(GRID)
    return (y // size + x // size) % 2 == 0


def block_medians(a, use, size=7, least=15):
    y, x = np.indices(GRID)
    key = (y // size * 1000 + x // size)[use & np.isfinite(a)]
    _, inv = np.unique(key, return_inverse=True)
    v = a[use & np.isfinite(a)]
    groups = np.split(v[np.argsort(inv, kind="stable")], np.cumsum(np.bincount(inv))[:-1])
    return np.array([np.median(g) for g in groups if len(g) >= least])


def rms(v):
    return round(float(np.sqrt(np.mean(np.square(v)))), 4) if len(v) else None


def holdout(d):
    """Fit on alternating 14 arcsec squares, score 7 arcsec block medians elsewhere."""
    out = {}
    mark = folds()
    for label, keep in (("fold A", mark), ("fold B", ~mark)):
        _, form, level = fit(d, keep)
        cor = {k: surface(d, k, form, level) for k in WF}
        res = {}
        for p, q, ok in pairs(d, ~keep):
            diff, change = d[p] - d[q], cor[p] - cor[q]
            for tag, z in (("before", diff), ("after", diff - change)):
                res.setdefault(tag, []).append(block_medians(z, ok))
        out[label] = {k: rms(np.concatenate(v)) for k, v in res.items()}
        out[label]["blocks"] = int(sum(map(len, res["before"])))
        # Steps across chip borders on held-out sky. No border entered this fit.
        color, form, level = fit(d, keep, step=False)
        sky = templates(d) @ color
        moved = {k: d[k] - surface(d, k, form, level) for k in WF}
        for tag, z in (("before", d), ("after", moved)):
            found = {f"{p}|{q}": s for p, q, s in borders(d, z, sky, ~keep)}
            out[label]["border " + tag] = {k: round(v, 3) for k, v in found.items()}
            out[label]["border rms " + tag] = rms(list(found.values()))
    return out


def main(root, hst, dest, band="F336W"):
    cv2.setNumThreads(3)
    warnings.simplefilter("ignore", FITSFixedWarning)
    d, rows = measure(hst, band)
    color, form, level = fit(d)
    cor, den, inner = field(d, hst, rows, form, level)
    with fits.open(hst / f"v12/matched205/{band}.fits") as h:
        wht = h["WHT"].data
        ok = wht > 1e-3
        print("weight check", np.round(np.percentile(den[ok] / wht[ok], [1, 50, 99]), 4))
    faint = d["clean"] & (d["f5"] < 0.5) & (d["uv"] < 5)
    # The new terms are relative. Keep the absolute level that V8 chose.
    zero = float(np.nanmedian(cells(np.where(ok, cor, np.nan))[faint]))
    cor -= zero
    report = {
        "band": band,
        "terms": dict(zip(("dome", "plane_u", "plane_v"), form.tolist())),
        "levels": level,
        "pc1": inner,
        "zero": zero,
        "correction_percentiles": np.percentile(cor[ok], [0, 1, 50, 99, 100]).tolist(),
        "holdout": holdout(d),
    }
    print(json.dumps(report, indent=1))
    dest.mkdir(parents=True, exist_ok=True)
    source = root / f"Work/HST_blue/{band}.fits"
    with fits.open(source) as h:
        a, head = h["DISPLAY"].data, h["DISPLAY"].header.copy()
        out = (a - cor).astype("f4")
        np.testing.assert_array_equal(np.isfinite(out), np.isfinite(a))
        for key in ("CHECKSUM", "DATASUM"):
            head.remove(key, ignore_missing=True)
        head["HISTORY"] = "Shared WF dome, one WF4 plane and small chip constants removed."
        head["HISTORY"] = "Relative sky only. Script ic2163_f336_sky.py."
        fits.HDUList(
            [
                fits.PrimaryHDU(),
                fits.ImageHDU(out, head, name="DISPLAY"),
                fits.ImageHDU(h["SHARE"].data, name="SHARE"),
            ]
        ).writeto(dest / f"{band}.fits", checksum=True)
    (dest / f"{band}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("hst", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--band", default="F336W")
    main(**vars(p.parse_args()))
