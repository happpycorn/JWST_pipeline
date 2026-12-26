"""One continuum relation per filter from survey images, and one sky constant per layer.

The constants are fitted on training cells. A fifth of the cells only checks them.
"""

from dataclasses import dataclass

import numpy as np
from astropy.table import Table
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from telescopes.hst.measure import CELL, cells


@dataclass(frozen=True)
class Filter:
    """refs: survey bands that describe the filter.

    borrow takes the relation of another filter, for a field too small to fit one.
    line sets it to zero, for a narrow band, and uses only the darkest cells.
    open_first lets the first layer use bright cells too.
    """

    refs: str
    noise: float = 0.07
    borrow: str | None = None
    line: bool = False
    open_first: bool = False


def mask(stars, grid):
    """Cells away from Gaia stars, and the cells held out for the check."""
    t = Table.read(stars, format="ascii.csv")
    x, y = grid.wcs().world_to_pixel_values(t["ra"], t["dec"])
    middle = (CELL - 1) / 2
    i, j = np.indices(cells(grid.shape))
    d, _ = cKDTree(np.stack([(x - middle) / CELL, (y - middle) / CELL], 1)).query(
        np.stack([j, i], 2)
    )
    return (d > 5), ((j // 15 + 2 * (i // 15)) % 5) == 0


def fit(measures, band, setup, survey, regions, previous):
    """Relation and constants of one filter. regions: from `mask`. previous: earlier fits."""
    paths = measures.glob(band + "*.npz")
    names = [p.stem for p in paths]
    n = len(names)
    refs = setup.refs
    fields = np.stack([survey[k] for k in refs], 2)
    norm = np.nanpercentile(fields, 80, axis=(0, 1))
    x = fields / norm
    use, hold = regions
    use = use & np.isfinite(x.sum(2))
    faint = use & (x.max(2) < np.nanpercentile(x.max(2)[use], 88))
    sky = np.stack([np.load(p)["sky"] for p in paths])
    tiles = np.stack([np.load(p)["tiles"] for p in paths])
    candidates = np.isfinite(sky) & faint
    if setup.open_first:
        candidates[0] = np.isfinite(sky[0]) & use
    noise = setup.noise
    if setup.borrow:
        model = previous[setup.borrow]["coeff"]
        candidates = np.isfinite(sky) & use
    elif setup.line:
        model = [0.0]
        candidates = (
            np.isfinite(sky)
            & use
            & (x[:, :, 0] < np.nanpercentile(x[:, :, 0][np.isfinite(sky[0])], 40))
        )
    else:
        model = None
    k, y, z = np.nonzero(candidates & ~hold)
    u = x[y, z]
    v = sky[k, y, z]
    print(band, n, np.bincount(k, minlength=n), flush=True)
    init = np.array([np.median(v[k == j]) if (k == j).any() else 0 for j in range(n)])
    if model is None:

        def res(q):
            return u @ q[: len(refs)] + q[len(refs) :][k] - v

        sol = least_squares(
            res,
            np.r_[np.ones(len(refs)), init],
            bounds=(np.r_[np.zeros(len(refs)), np.full(n, -np.inf)], np.inf),
            loss="soft_l1",
            f_scale=noise,
        )
        if not sol.success:
            raise ValueError(band)
        model = sol.x[: len(refs)] / norm
    expected = fields @ np.asarray(model)
    delta = sky - expected
    offsets = np.array(
        [np.median(delta[j][candidates[j] & ~hold]) if (k == j).any() else 0 for j in range(n)]
    )
    # Each pair supplies one robust constraint. Avoid double counting highly correlated cells.
    pairs = []
    for i in range(n):
        for j in range(i):
            ok = np.isfinite(tiles[i] + tiles[j]) & use
            if (ok & ~hold).sum() < 30:
                continue
            a, b = tiles[i], tiles[j]
            valid = ok & ~hold
            valid &= (a < np.nanpercentile(a[valid], 96)) & (b < np.nanpercentile(b[valid], 96))
            diff = (a - b)[valid]
            slope = None
            if np.std(b[valid]) > 0.3 and valid.sum() > 150:
                fit = least_squares(
                    lambda p, x=b[valid], y=a[valid]: p[0] * x.astype(float) + p[1] - y,
                    [1, np.median(diff)],
                    loss="soft_l1",
                    f_scale=noise * 2,
                )
                slope = float(fit.x[0])
            pairs.append(
                {
                    "i": i,
                    "j": j,
                    "median": float(np.median(diff)),
                    "size": len(diff),
                    "scale": slope,
                }
            )

    # Keep the header photometric scaling. Constrain additive disagreements jointly.
    def residual(o):
        terms = list((o - offsets) * np.sqrt(np.minimum(1, np.bincount(k, minlength=n) / 1000)))
        for row in pairs:
            i, j = row["i"], row["j"]
            terms.append((o[i] - o[j] - row["median"]) * min(2.4, np.sqrt(row["size"] / 160)))
        return np.array(terms)

    final = least_squares(residual, offsets).x
    for i in range(n):
        if not (k == i).any() and not any(i in [r["i"], r["j"]] for r in pairs):
            raise ValueError(names[i])

    def stats(a):
        return None if not len(a) else float(np.median(np.abs(a)))

    before = []
    after = []
    for row in pairs:
        i, j = row["i"], row["j"]
        ok = use & hold & np.isfinite(tiles[i] + tiles[j])
        d = (tiles[i] - tiles[j])[ok]
        f = d - final[i] + final[j]
        row.update(test=int(ok.sum()), before=stats(d), after=stats(f))
        before.extend(d)
        after.extend(f)
    test = candidates & hold
    info = {
        "names": names,
        "refs": refs,
        "coeff": list(model),
        "sky": offsets.tolist(),
        "subtract": final.tolist(),
        "pairs": pairs,
        "overlap": [stats(before), stats(after)],
        "sky_test": [stats(delta[test]), stats((delta - final[:, None, None])[test])],
        "cells": np.bincount(k, minlength=n).tolist(),
    }
    print(
        band,
        np.round(model, 5),
        info["overlap"],
        info["sky_test"],
        np.round(final, 3),
        flush=True,
    )
    return info
