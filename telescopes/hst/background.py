"""Sky constants from fields wider than the mosaic, with UV and optical survey templates.

Surveys only constrain constants. They never fill HST pixels.
"""

import json
from dataclasses import dataclass

import cv2
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from telescopes.hst.grid import Grid
from telescopes.hst.measure import CELL, cells
from telescopes.hst.project import deposit, good_pixels, planes, registration


@dataclass(frozen=True)
class Field:
    """Sky cells of the mosaic with `pad` more on each side. Radii in cells of 1 arcsec."""

    grid: Grid
    pad: int = 124
    ring: tuple = (185, 250)  # Sky for the survey images.
    clear: float = 7  # Distance to Gaia stars.
    far: tuple = (190, 245)  # Zero of the UV image.
    far_clear: float = 8

    @property
    def shape(self):
        return tuple(n + 2 * self.pad for n in cells(self.grid.shape))

    @property
    def inner(self):
        return tuple(slice(self.pad, self.pad + n) for n in cells(self.grid.shape))

    def offsets(self):
        """Cells from the middle of the mosaic."""
        y, x = np.indices(self.shape)
        h, w = self.shape
        return x - (w - 1) / 2, y - (h - 1) / 2

    def test(self):
        y, x = np.indices(self.shape) - self.pad
        return (x // 15 + 2 * (y // 15)) % 5 == 0

    def middle(self):
        return (self.grid.shape[1] - 1) / 2, (self.grid.shape[0] - 1) / 2

    def sky(self):
        x, y = self.offsets()
        u, v = self.middle()
        return self.grid.wcs().pixel_to_world_values(u + CELL * x, v + CELL * y)


def smooth(a, sigma=3, minfrac=0.85):
    def blur(z):
        return cv2.GaussianBlur(z.astype("f4"), (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)

    good = np.isfinite(a)
    mass = blur(good)
    return np.where(mass > minfrac, blur(np.where(good, a, 0)) / np.maximum(mass, 0.01), np.nan)


def survey(images, stars, field, bands="uvg"):
    """Masked, plane-subtracted sums of survey exposures. Returns the fields and a log."""
    X, Y = field.offsets()
    R = np.hypot(X, Y)
    u0, v0 = field.middle()
    w = field.grid.wcs()
    ra, dec = field.sky()
    t = Table.read(stars, format="ascii.csv")
    x, y = w.world_to_pixel_values(t["ra"], t["dec"])
    dist, _ = cKDTree(np.column_stack(((x - u0) / CELL, (y - v0) / CELL))).query(
        np.stack((X, Y), 2)
    )
    outside = (R > field.ring[0]) & (R < field.ring[1]) & (dist > field.clear)
    plane = np.stack([np.ones_like(X), X / 200, Y / 200], axis=2)
    fields = {"dist": dist}
    info = {}
    for band in bands:
        num = np.zeros_like(X)
        den = num.copy()
        hits = den.copy()
        for p in images.glob(band + "_*[0-9].fits"):
            a, h = fits.getdata(p, header=True)
            a = a.astype("f4")
            a[fits.getdata(p.with_name(p.stem + "_mask.fits")) != 0] = np.nan
            u, v = WCS(h).world_to_pixel_values(ra, dec)
            a = map_coordinates(smooth(a, 1.35, 0.9), [v, u], order=1, cval=np.nan)
            a *= 10 ** (0.4 * (26.5 - h["ZPAPPROX"]))
            f = smooth(a, 3)
            ok = outside & np.isfinite(f)
            for _ in range(5):
                par = np.linalg.lstsq(plane[ok], f[ok], rcond=None)[0]
                res = f - plane @ par
                sigma = 1.4826 * np.median(abs(res[ok]))
                ok = outside & (abs(res) < 3 * sigma)
            signal = a - plane @ par
            weight = np.isfinite(signal) / sigma**2
            num += np.nan_to_num(signal) * weight
            den += weight
            hits += weight > 0
            info[p.stem] = [
                float(h["EXPTIME"]),
                float(h["ZPAPPROX"]),
                *par.tolist(),
                float(sigma),
            ]
            print(p.stem, np.round(info[p.stem], 3), flush=True)
        template = smooth(np.where(hits >= 2, num / np.maximum(den, 1e-12), np.nan), 3)
        fields[band] = template
        fields[band + "_n"] = hits
    return fields, info


def wide_tiles(groups, key, field, measures, source="registration", fine=4):
    """Sky tiles of one group beyond the mosaic, on pixels `fine` times coarser."""
    bits = json.loads((groups / f"{key}/run.json").read_text())["params"]["final_bits"]
    step = CELL // fine
    w = field.grid.registered(registration(groups, key, source))
    w.wcs.crpix = (w.wcs.crpix - 0.5 + field.pad * CELL) / fine + 0.5
    w.wcs.cd *= fine
    w.pscale = field.grid.scale * fine
    w.pixel_shape = (field.shape[1] * step, field.shape[0] * step)
    w.wcs.set()

    def shrink(t):
        return cv2.resize(t, field.shape[::-1], interpolation=cv2.INTER_AREA)

    tiles = {}
    for chip, row in enumerate(json.loads((groups / f"{key}/projected.json").read_text()), 1):
        out = planes(w.array_shape)
        for n, e in enumerate(row["exposures"], 1):
            with fits.open(groups / f"{key}/{e['file']}") as h:
                good = good_pixels(h["DQ", chip].data, bits)
                good &= np.isfinite(h["SCI", chip].data)
                deposit(out, h, chip, good, w, e, n, area=fine**2)
        sci, wt, _ = out
        rel = np.clip(wt / np.percentile(wt[wt > 0], 80), 0, 1)
        count = shrink(rel)
        tile = np.where(count > 0.60, shrink(sci * rel) / np.maximum(count, 0.1), np.nan)
        name = row["name"]
        old = np.load(measures / (name + ".npz"))["tiles"]
        change = np.nanpercentile(tile[field.inner] - old, [16, 50, 84])
        print(name, np.isfinite(tile).sum(), np.round(change, 3), flush=True)
        tiles[name] = tile
    return tiles


def templates(t, uv_image, field):
    """UV and optical light in the field cells, and the cells to use. t: from `survey`."""
    R = np.hypot(*field.offsets())
    a, h = fits.getdata(uv_image, header=True)
    ra, dec = field.sky()
    x, y = WCS(h).world_to_pixel_values(ra, dec)
    uv = smooth(map_coordinates(a, [y, x], order=1, cval=np.nan), 2.4)
    far = (R > field.far[0]) & (R < field.far[1]) & (t["dist"] > field.far_clear)
    uv = (uv - np.nanmedian(uv[far])) * 1000
    g = t["g"]
    return uv, g, (t["dist"] > field.clear) & np.isfinite(g + uv)


def fit(measures, h, m, light, field, scale):
    """Extra constants for the layers of one filter.

    h: wide tiles by layer. m: first sky fit of the filter. light: from `templates`.
    scale: residual where the loss turns linear. Layers come in fours, the PC1 chip
    first. PC1 holds bright structure, so only overlaps set its constant.
    """
    uv, g, keep = light
    CROP, TEST = field.inner, field.test()
    fields = []
    for name, o in zip(m["names"], m["subtract"]):
        a = h[name].copy()
        # Use the original tiles in the footprint. Register the outer tiles
        # to their median difference on unmasked common cells.
        old = np.load(measures / (name + ".npz"))["tiles"]
        delta = a[CROP] - old
        a -= np.nanmedian(delta[keep[CROP]])
        a[CROP] = old
        fields.append(smooth(a - o, 3.25, 0.94))
    f = np.stack(fields)
    free = len(f) - len(f) // 4
    use = keep & ~TEST & (g < 5) & (g > -0.35) & (uv < 7) & (uv > -1.4)
    i, y, x = np.nonzero(use & np.isfinite(f) & (np.arange(len(f))[:, None, None] % 4 != 0))
    design = np.stack([uv[y, x], g[y, x]], 1)
    data = f[i, y, x]

    def residual(p):
        return design @ p[:2] + p[2:][i - i // 4 - 1] - data

    sol = least_squares(
        residual,
        np.r_[0.02, 0.05, np.zeros(free)],
        loss="soft_l1",
        f_scale=scale,
        bounds=(np.r_[0, 0, np.full(free, -np.inf)], np.inf),
    )
    if not sol.success:
        raise ValueError(sol.message)
    par = sol.x
    model = par[0] * uv + par[1] * g
    anchors = []
    counts = []
    for j, a in enumerate(f):
        ok = np.isfinite(a) & use
        counts.append(int(ok.sum()))
        if j % 4 == 0 or ok.sum() < 60:
            ok = np.isfinite(a) & keep & ~TEST
        anchors.append(float(np.median((a - model)[ok])))
    anchors = np.array(anchors)
    pairs = m["pairs"]

    def balance(z):
        terms = list(
            (z - anchors)
            * np.minimum(1, np.sqrt(np.array(counts) / 450))
            * (np.arange(len(f)) % 4 != 0)
        )
        for p in pairs:
            a, c = p["i"], p["j"]
            d = p["median"] - m["subtract"][a] + m["subtract"][c]
            terms.append((z[a] - z[c] - d) * min(2.5, np.sqrt(p["size"] / 180)))
        return terms

    opt = least_squares(balance, anchors, loss="soft_l1", f_scale=scale).x
    stats = {}
    for label, sel in [
        ("dark", (g < 0.4) & (abs(uv) < 1)),
        ("faint", (g < 4) & (uv < 6)),
        ("overlap", None),
    ]:
        if sel is None:
            diffs = []
            for p in pairs:
                a, c = p["i"], p["j"]
                aa, cc = [
                    np.load(measures / (m["names"][k] + ".npz"))["tiles"] - m["subtract"][k]
                    for k in (a, c)
                ]
                d = (aa - cc)[(keep & TEST)[CROP] & np.isfinite(aa + cc)]
                diffs.append(np.stack([d, d - opt[a] + opt[c]]))
            res = np.hstack(diffs)
        else:
            take = sel & TEST & keep & np.isfinite(f)
            d = f - model
            res = np.stack([d[take], (d - opt[:, None, None])[take]])
        stats[label] = {
            "n": res.shape[1],
            "med": np.median(res, axis=1).tolist(),
            "mad": np.median(abs(res), axis=1).tolist(),
        }
    return {
        "names": m["names"],
        "nu_g": par[:2].tolist(),
        "counts": counts,
        "anchors": anchors.tolist(),
        "extra_subtract": opt.tolist(),
        "stats": stats,
    }
