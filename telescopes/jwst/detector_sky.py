"""MIRI imaging background after stage 3, without a surface fitted to the galaxies.

1. `columns`: offsets of the detector columns, measured on every exposure.
2. `outer_sky` and `subtract_plane`: one plane through the blank sky. It only serves to
   find stars and blank sky for the next stage.
3. `table`, `fit`: a pattern fixed to the detector plus one level per exposure. Each visit
   is corrected with the blank sky of the other visits, so none is fitted to its own sky.

`replay` repeats the weights and rejection of the mosaic and carries a correction from the
detector to the sky, so the mosaic itself is resampled only once. Light that falls on the
same detector rows or columns in several visits remains ambiguous.

The exposures must be the ones aligned for stage 3 (*_tweakreg.fits).
"""

import json
import warnings
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from astropy.stats import mad_std, sigma_clip
from astropy.wcs import WCS
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import distance_transform_edt, map_coordinates

from telescopes.jwst.miri_selfblur import MIRI_SIGMA, miri_offsets

DETECTOR = (1024, 1032)
BIN = 8  # native detector pixels
CELL = 16  # reference grid pixels
SMOOTH = 1.5  # detector bins
SUPPORT = 2  # training visits per detector bin


@dataclass(frozen=True)
class Band:
    """One stage 3 mosaic with its exposures, in time order within each visit."""

    mosaic: Path
    exposures: tuple
    levels: tuple  # Sky level that stage 3 removed from each exposure
    visit: np.ndarray  # Visit number of each exposure

    @classmethod
    def read(cls, mosaic):
        """Levels come from the offset record that mosaic.py leaves beside the mosaic."""
        record = next(mosaic.parent.glob("_bg_offsets_cache*.json"))
        items = sorted(json.loads(record.read_text())["offsets"].items())
        visit = np.unique([name.split("_")[0] for name, _ in items], return_inverse=True)[1]
        return cls(
            mosaic, tuple(mosaic.parent / n for n, _ in items), tuple(v for _, v in items), visit
        )


# --- geometry and small tools ------------------------------------------------


def mapping(ref, w, ys, xs, *, inverse=None):
    # Sample the smooth WCS on a mesh, checking held-out pixel coordinates.
    transform = inverse or w.world_to_pixel_values

    def grid(t):
        return np.linspace(t.start, t.stop - 1, 2 + (t.stop - t.start) // 24)

    yy, xx = grid(ys), grid(xs)
    u, v = transform(*ref.pixel_to_world_values(*np.meshgrid(xx, yy)))
    y, x = np.arange(ys.start, ys.stop), np.arange(xs.start, xs.stop)
    a, b = [
        RectBivariateSpline(yy, xx, q)(y, x).astype("f4" if inverse is None else "f8")
        for q in (u, v)
    ]
    test = np.s_[11::61, 9::67]
    tx, ty = transform(*ref.pixel_to_world_values(*np.meshgrid(x[9::67], y[11::61])))
    assert np.max(np.hypot(a[test] - tx, b[test] - ty)) < 0.01
    return a, b


def remap(a, coords):
    return cv2.remap(
        a,
        *coords,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=float("nan"),
    )


def cutout(w, ref, shape):
    """Slices of the grid `ref` that one exposure with WCS w can reach."""
    edges = np.linspace(0, 1, 21)
    x, y = [
        np.array([edges, 1 - edges, edges * 0, edges * 0 + 1]).ravel() * size
        for size in DETECTOR[::-1]
    ]
    x, y = ref.world_to_pixel_values(*w.pixel_to_world_values(x, np.roll(y, 42)))
    return tuple(
        slice(max(0, int(z.min()) - 3), min(limit, int(z.max()) + 5))
        for z, limit in zip((y, x), shape)
    )


def smooth(z, mask, sigma):
    def blur(a):
        return cv2.GaussianBlur(a.astype("f4"), (0, 0), sigma)

    w = blur(mask)
    return np.where(w > 0.15, blur(np.where(mask, z, 0)) / np.maximum(w, 0.15), np.nan)


def mad(z):
    return float(1.4826 * np.nanmedian(np.abs(z - np.nanmedian(z))))


def frame(path):
    with fits.open(path) as h:
        a = h["SCI"].data.astype("f4")
        a[h["DQ"].data != 0] = np.nan
        return a, WCS(h["SCI"].header)


def project(path, ref, shape):
    """A mosaic on the common grid `ref`. Pixels without weight are NaN."""
    with fits.open(path) as h:
        image = h["SCI"] if "SCI" in h else h[0]
        a = image.data.astype("f4")
        if "WHT" in h:
            a[h["WHT"].data <= 0] = np.nan
        return remap(a, mapping(ref, WCS(image.header), *(slice(0, n) for n in shape)))


def exposure_count(band, ref, shape):
    """Number of exposures behind each pixel of the common grid."""
    count = np.zeros(shape, "u1")
    for path, level in zip(band.exposures, band.levels):
        a, w = frame(path)
        sl = cutout(w, ref, shape)
        count[sl] += np.isfinite(remap(a - level, mapping(ref, w, *sl)))
    return count


# --- detector columns --------------------------------------------------------


def columns(band):
    """{exposure name: (split-half score, offset of every detector column)}."""
    rows = {}
    for path in band.exposures:
        a, _ = frame(path)
        delta, score = miri_offsets(a, ~np.isfinite(a))
        rows[path.name] = (score, delta.tolist())
    return rows


def replay(band, correction):
    """Carry a detector correction to the mosaic with its own weights and rejection.

    correction(k, y, x) samples the correction of exposure k at detector positions.
    Returns the correction on the mosaic grid and the error of the replayed mosaic, which
    must stay near zero. The mosaic itself is never replaced by its approximate replay.
    """
    from stdatamodels.jwst import datamodels

    mosaic, header = fits.getdata(band.mosaic, header=True)
    ref = WCS(header)
    patches = []
    for k, (path, level) in enumerate(zip(band.exposures, band.levels)):
        a, w = frame(path)
        a -= level
        weights = np.minimum(distance_transform_edt(np.isfinite(a) & (a != 0)) / 15, 1).astype("f4")
        sl = cutout(w, ref, mosaic.shape)
        with datamodels.open(str(path)) as model:
            inverse = partial(model.meta.wcs.invert, with_bounding_box=False)
            u, v = mapping(ref, w, *sl, inverse=inverse)
        coords = np.array([v, u])
        z = map_coordinates(a, coords, order=1, cval=np.nan)
        weight = map_coordinates(weights, coords, order=1, cval=0.0)
        patches.append((*sl, z, weight, correction(k, v, u)))
    delta = np.full(mosaic.shape, np.nan, "f4")
    error = np.full(mosaic.shape, np.nan, "f4")
    for i in range(0, len(mosaic), 80):
        j = min(len(mosaic), i + 80)
        active = [p for p in patches if p[0].start < j and p[0].stop > i]
        if not active:
            continue
        z = np.full((len(active), j - i, mosaic.shape[1]), np.nan, "f4")
        ww, dc = np.zeros_like(z), np.zeros_like(z)
        for k, (y, x, *parts) in enumerate(active):
            lo, hi = max(i, y.start), min(j, y.stop)
            for out, part in zip((z, ww, dc), parts):
                out[k, lo - i : hi - i, x] = part[lo - y.start : hi - y.start]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clip = sigma_clip(z, sigma=3, maxiters=3, axis=0, stdfunc=mad_std).mask
        ww[clip] = 0
        total = ww.sum(0)
        ok = total > 0
        error[i:j][ok] = np.nansum(z * ww, axis=0)[ok] / total[ok] - mosaic[i:j][ok]
        delta[i:j][ok] = (dc * ww).sum(0)[ok] / total[ok]
    if np.nanpercentile(abs(error), 95) >= 0.001:
        raise ValueError(f"The replay does not reproduce {band.mosaic.name}")
    return delta, error


def correct_columns(band, table, out):
    """Write the mosaic without its column offsets. table: result of `columns`."""
    offsets = [np.asarray(table[path.name][1], dtype="f4") for path in band.exposures]
    delta, error = replay(band, lambda k, y, x: map_coordinates(offsets[k], [x], order=1, cval=0.0))
    write_columns(band.mosaic, np.where(np.isfinite(error), delta, 0), error, out)


def write_columns(mosaic, delta, error, out):
    a, hdr = fits.getdata(mosaic, header=True)
    seen = np.isfinite(a)
    result = a - delta.astype("f4")
    hdr["BUNIT"] = "MJy/sr"
    hdr["COLTRIAL"] = True
    hdr["COLSIG"] = MIRI_SIGMA
    hdr.add_history("Mosaic minus projected MIRI column offsets. Levels retained.")
    hdr.add_history("GWCS replay of DQ mask, feather weights and clipping. See REPLAY.")
    foot = WCS(hdr).to_header()
    fits.HDUList(
        [
            fits.PrimaryHDU(result, hdr),
            fits.ImageHDU(np.where(seen, delta, np.nan).astype("f4"), hdr, name="CORRECTION"),
            fits.ImageHDU(error, hdr, name="REPLAY"),
            fits.ImageHDU(seen.astype("u1"), foot, name="FOOTPRINT"),
        ]
    ).writeto(out, checksum=True, overwrite=True)


# --- plane through the outer sky ---------------------------------------------


def outer_sky(mosaics, seen, stars, side, reach):
    """Blank pixels of the common grid, away from stars and compact sources.

    mosaics: one signed image per band. seen: pixels that every band covers well.
    stars: x, y of catalog stars. side: signed distance from the middle of the target, used
    beyond `reach` for the noise of the source search.
    """
    good, bad = seen.copy(), np.zeros(seen.shape, "u1")
    for u, v in zip(*stars):
        cv2.circle(bad, (round(u), round(v)), 20, 1, -1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    for z in mosaics:
        valid = np.isfinite(z)
        good &= valid
        diff = smooth(z, valid, 2) - smooth(z, valid, 12)
        bright = diff > 5 * mad(diff[valid & (abs(side) > reach)])
        bad |= cv2.dilate(bright.astype("u1"), kernel)
    return good & (bad == 0)


def cells(z, mask, side, n=64):
    """x, y, side and median of every block of n x n pixels that is mostly blank."""
    rows = []
    for i in range(0, len(z) - n + 1, n):
        for j in range(0, z.shape[1] - n + 1, n):
            sl = np.s_[i : i + n, j : j + n]
            m = mask[sl] & np.isfinite(z[sl])
            if m.mean() < 0.5:
                continue
            y, x = np.nonzero(m)
            rows.append(
                [
                    j + x.mean(),
                    i + y.mean(),
                    float(np.median(side[sl][m])),
                    np.median(z[sl][m]),
                ]
            )
    return np.array(rows)


def fit_plane(t):
    x, y, _, z = t.T
    a = np.column_stack([(x - 1500) / 1000, (y - 1050) / 1000, np.ones(len(x))])
    if np.linalg.matrix_rank(a) < 3:
        raise ValueError("Insufficient sky geometry for a plane")
    w = np.ones(len(x))
    for _ in range(10):
        p = np.linalg.lstsq(a * w[:, None], z * w, rcond=None)[0]
        e = z - a @ p
        w = 1 / np.hypot(1, e / max(1.5 * mad(e), 1e-6))
    return p


def plane(p, x, y):
    return p[2] + p[0] * ((x - 1500) / 1000) + p[1] * ((y - 1050) / 1000)


def subtract_plane(path, out, p, ref):
    """Subtract the plane p, given on the grid `ref`, on the native grid of a column file."""
    with fits.open(path) as h:
        hdr = h[0].header.copy()
        z = h[0].data.astype("f4")
        footprint = h["FOOTPRINT"].data.copy()
        assert hdr["COLTRIAL"] and hdr["BUNIT"] == "MJy/sr"
        np.testing.assert_equal(footprint, np.isfinite(z))
    native = WCS(hdr)
    x, y = mapping(native, ref, *[slice(0, n) for n in z.shape])
    model = plane(p, x, y).astype("f4")
    model[footprint == 0] = np.nan
    flat = z - model
    hdr["BGTYPE"] = "PLANE"
    hdr["BGZERO"] = ("RELATIVE", "Outer sky referenced, signed MJy/sr")
    hdr.add_history("Column-corrected mosaic minus a robust outer-sky plane. See BG_MODEL.")
    wcs = native.to_header()
    wh = wcs.copy()
    wh["BUNIT"] = hdr["BUNIT"]
    wcs["MASKTYPE"] = "OBSERVED"
    fits.HDUList(
        [
            fits.PrimaryHDU(flat, hdr),
            fits.ImageHDU(model, wh, name="BG_MODEL"),
            fits.ImageHDU(footprint, wcs, name="FOOTPRINT"),
        ]
    ).writeto(out, checksum=True, overwrite=True)
    return flat


# --- detector pattern and exposure levels ------------------------------------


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


def enlarge(p, shape=DETECTOR):
    return cv2.resize(p.astype("f4"), shape[::-1], interpolation=cv2.INTER_LINEAR)


def pattern(det, visit, train, sigma=SMOOTH):
    """Detector pattern from blank bins seen by at least two training visits."""
    use = np.isin(visit, train)
    d, v = det[use], visit[use]
    n = np.sum([np.isfinite(d[v == k]).any(0) for k in np.unique(v)], axis=0)
    _, p = solve(np.where(n >= SUPPORT, d, np.nan).reshape(len(d), -1))
    p = p.reshape(det.shape[1:])
    return fill(p, sigma), n


def at(p, pos):
    """Sample a detector map in bins at native positions of sky cells."""
    return map_coordinates(p, (pos[::-1] - (BIN - 1) / 2) / BIN, order=1, mode="nearest").astype(
        "f4"
    )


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


def blank_sky(flats, ref, shape, galaxy):
    """Blank mask on the common grid from plane-corrected images, stars grown by 12 px.

    galaxy: generous outline of everything extended, as x, y corners on the grid.
    """
    gal = np.zeros(shape, "u1")
    cv2.fillPoly(gal, [np.asarray(galaxy)], 1)
    bad = gal > 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    for path in flats:
        z = project(path, ref, shape)
        ok = np.isfinite(z)
        d = smooth(z, ok, 2) - smooth(z, ok, 14)
        hit = np.nan_to_num(d) > 4 * mad(d[(gal == 0) & ok])
        bad |= cv2.dilate(hit.astype("u1"), kernel) > 0
        bad |= ~ok
    return ~bad


def table(band, columns, ref, blank):
    """Median detector bins on blank sky, and sky cells of every exposure.

    columns: result of `columns` for this band. blank: mask on the grid `ref`.
    Returns the bins, the cells and the detector position (x, y) of each cell.
    """
    grid, count = tuple(n // CELL for n in blank.shape), len(band.exposures)
    det = np.full((count, *(n // BIN for n in DETECTOR)), np.nan, "f4")
    sky = np.full((count, *grid), np.nan, "f4")
    pos = np.full((count, 2, *grid), -1, "f4")
    mid = [(np.arange(n) + 0.5) * CELL - 0.5 for n in grid]
    yy, xx = np.meshgrid(*mid, indexing="ij")
    for i, (path, level) in enumerate(zip(band.exposures, band.levels)):
        a, w = frame(path)
        a -= level + np.asarray(columns[path.name][1], "f4")
        m = cv2.remap(
            blank.astype("u1"),
            *mapping(w, ref, *(slice(0, n) for n in DETECTOR)),
            cv2.INTER_NEAREST,
        )
        det[i] = block(np.where(m > 0, a, np.nan), BIN, np.nanmedian, 0.4)
        sl = cutout(w, ref, blank.shape)
        # Whole cells only, so every exposure is averaged on the same sky pixels.
        sl = tuple(slice(s.start // CELL * CELL, s.stop // CELL * CELL) for s in sl)
        q = tuple(slice(s.start // CELL, s.stop // CELL) for s in sl)
        sky[(i, *q)] = block(remap(a, mapping(ref, w, *sl)), CELL, np.nanmedian, 0.9)
        world = ref.pixel_to_world_values(xx[q], yy[q])
        pos[(i, slice(None), *q)] = w.world_to_pixel_values(*world)
    return det, sky, pos


def crossfit(det, visit, sigma=SMOOTH):
    """One pattern per visit, estimated from all the others."""
    every = np.unique(visit)
    q = [pattern(det, visit, every[every != v], sigma) for v in every]
    return tuple(np.array(a) for a in zip(*q))


def sky_cells(sky, blank):
    """Blank cells, and faint cells usable for levels."""
    h, w = sky.shape[1:]
    frac = blank[: h * CELL, : w * CELL].reshape(h, CELL, w, CELL).mean((1, 3))
    first = np.nanmedian(sky, 0)
    faint = np.isfinite(first) & (first < np.nanpercentile(first, 80))
    return frac >= 0.6, faint


def fit(det, sky, pos, blank, visit):
    """Pattern of every visit, level of every exposure and training visits per bin."""
    clean, faint = sky_cells(sky, blank)
    p, n = crossfit(det, visit)
    r = sky - np.array([at(p[v], q) for v, q in zip(visit, pos)])
    return p, levels(r.reshape(len(r), -1), clean.ravel(), faint.ravel()), n


def correct_pattern(band, p, level, source, out):
    """Write the column-corrected mosaic `source` without the pattern and the levels."""

    def sample(k, y, x):
        field = enlarge(p[band.visit[k]]) + np.float32(level[k])
        return map_coordinates(field, np.array([y, x]), order=1, mode="nearest")

    delta, error = replay(band, sample)
    if (np.isfinite(fits.getdata(band.mosaic)) & ~np.isfinite(delta)).any():
        raise ValueError("The correction misses observed pixels")
    write_pattern(source, delta, p, out)
    return np.nanpercentile(abs(error), [50, 95, 99.9]).tolist()


def write_pattern(source, delta, p, out):
    with fits.open(source) as h:
        z, hdr = h[0].data.astype("f4"), h[0].header.copy()
        foot = h["FOOTPRINT"].data.copy()
    assert hdr["COLTRIAL"] and hdr["BUNIT"] == "MJy/sr"
    np.testing.assert_equal(foot, np.isfinite(z))
    model = np.where(foot > 0, delta, np.nan).astype("f4")
    flat = z - model
    hdr["BGTYPE"] = ("DETPAT", "Detector pattern plus exposure levels")
    hdr["BGZERO"] = ("RELATIVE", "Blank sky referenced, signed MJy/sr")
    hdr.add_history(
        "Column-corrected mosaic minus a detector-fixed pattern and a level per exposure."
    )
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
    ).writeto(out, checksum=True, overwrite=True)
