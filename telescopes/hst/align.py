"""Register exposure groups on compact sources, withholding a fifth for validation."""

import json

import cv2
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.wcs import WCS
from scipy.spatial import cKDTree


def peaks(a, mask, threshold=5):
    a = np.where(mask, a, 0).astype("f4")
    b = cv2.GaussianBlur(a, (0, 0), 1.05) - cv2.GaussianBlur(a, (0, 0), 4)
    sigma = np.median(abs(b[::5, ::5][mask[::5, ::5]])) * 1.4826
    y, x = np.nonzero(
        (b == cv2.dilate(b, np.ones((9, 9), "uint8")))
        & (b > threshold * sigma)
        & (cv2.erode(mask.astype("uint8"), np.ones((11, 11), "uint8")) > 0)
    )
    use = (x > 7) & (x < a.shape[1] - 8) & (y > 7) & (y < a.shape[0] - 8)
    y, x = y[use], x[use]
    sel = np.argsort(-b[y, x])[:6000]
    x, y = x[sel], y[sel]
    j, i = np.mgrid[-5:6, -5:6].reshape(2, 1, -1)
    r = i * i + j * j
    d = a[y[:, None] + j, x[:, None] + i].astype(float)
    d -= np.median(d[:, r[0] >= 20], axis=1)[:, None]
    z = np.maximum(0, d) * np.exp(-r / 11)
    q = z / np.maximum(z.sum(1)[:, None], 1e-20)
    keep = (q.max(1) < 0.52) & (q.max(1) > 0.036) & (np.sum(q * r, 1) < 7.5)
    return np.stack([x + 1.28 * (q * i).sum(1), y + 1.28 * (q * j).sum(1)], 1)[keep]


def catalog(path, grid, mask="WHT"):
    """Compact sources of a mosaic, as zero-based pixels of `grid`."""
    with fits.open(path) as hd:
        a = hd["SCI"].data.astype("f4")
        pix = peaks(a, (hd[mask].data > 0) & np.isfinite(a), 4.5)
        sky = WCS(hd["SCI"].header).pixel_to_world_values(*pix.T)
        return np.stack(grid.wcs().world_to_pixel_values(*sky), 1)


def solve(src, ref):
    tree = cKDTree(ref)
    near = tree.query_ball_point(src, 35)
    i = np.repeat(np.arange(len(src)), [len(t) for t in near])
    j = np.array([n for t in near for n in t], dtype=int)
    dif = ref[j] - src[i]
    train = i % 5 != 0
    hist = np.histogram2d(*dif[train].T, bins=71, range=[[-35.5, 35.5]] * 2)[0]
    hist = cv2.GaussianBlur(hist, (5, 5), 0.85)
    initial = np.array(np.unravel_index(hist.argmax(), hist.shape)) - 35
    mat = np.c_[np.eye(2), initial]
    for limit in (2.8, 1.6, 1.25):
        pv = src @ mat[:, :2].T + mat[:, 2]
        d, k = tree.query(pv)
        use = (
            (d < limit)
            & (np.arange(len(src)) % 5 != 0)
            & (cKDTree(pv).query(ref[k])[1] == np.arange(len(src)))
        )
        if use.sum() < 3:
            break
        delta = ref[k[use]] - src[use]
        mat = np.c_[np.eye(2), np.median(delta, 0)]
        if use.sum() >= 12 and np.ptp(src[use], axis=0).max() > 400:
            new, _ = cv2.estimateAffinePartial2D(src[use], ref[k[use]], ransacReprojThreshold=1.1)
            if new is not None and np.max(abs(new[:, :2] - np.eye(2))) < 0.002:
                mat = new
    pv = src @ mat[:, :2].T + mat[:, 2]
    d, k = tree.query(pv)
    ok = (d < 1.5) & (cKDTree(pv).query(ref[k])[1] == np.arange(len(src)))
    test = ok & (np.arange(len(src)) % 5 == 0)
    return {
        "sources": len(src),
        "n": int(ok.sum()),
        "held": int(test.sum()),
        "before": float(np.median(np.linalg.norm(ref[k[ok]] - src[ok], axis=1)))
        if ok.any()
        else None,
        "median": float(np.median(d[ok])) if ok.any() else None,
        "held_median": float(np.median(d[test])) if test.any() else None,
        "matrix": mat.tolist(),
    }


def gaia_positions(table, epoch, grid):
    """Gaia DR3 stars at `epoch`, moved by their proper motions."""
    c = Table.read(table, format="ascii.csv")
    t = (epoch - c["ref_epoch"]) / 3.6e6
    d = c["dec"]
    ok = ~c["pmra"].mask & (c["ruwe"].filled(999) < 1.6)
    return np.stack(
        grid.wcs().world_to_pixel_values(
            (c["ra"] + t * c["pmra"] / np.cos(np.radians(d)))[ok],
            (d + c["pmdec"] * t)[ok],
        ),
        1,
    )


def group(groups, catalogs, key, ref, grid):
    """Shift, turn and scale of one group against the reference catalog."""
    path = catalogs / (key + ".npy")
    if not path.exists():
        np.save(catalogs.new(key + ".npy"), catalog(groups / f"{key}/native_drz.fits", grid))
        path = catalogs / (key + ".npy")
    info = solve(np.load(path), ref)
    groups.new(f"{key}/registration.json").write_text(json.dumps(info, indent=2))
    return info


def gaia(groups, catalogs, key, table, grid):
    """The same against Gaia, for a pointing with little overlap."""
    meta = json.loads((groups / f"{key}/run.json").read_text())
    year = Time(meta["inputs"][0]["meta"]["DATE-OBS"]).jyear
    info = solve(np.load(catalogs / (key + ".npy")), gaia_positions(table, year, grid))
    groups.new(f"{key}/gaia.json").write_text(json.dumps(info, indent=2))
    return info


def summary(info):
    keys = ("sources", "n", "held", "before", "median", "held_median")
    return [info[k] for k in keys] + np.round(np.array(info["matrix"])[:, 2], 2).tolist()
