"""Rim bias of a camera, from independent overlaps on the final grid."""

import itertools

import numpy as np

from telescopes.hst.combine import distance, feather, match
from telescopes.hst.measure import confidence, read


def stack(layers, rows, shape):
    """Weighted sum and weight of matched layers. rows: from the JSON of a mosaic."""
    num = np.zeros(shape, "f4")
    wt = np.zeros_like(num)
    for row in rows:
        a, w, sl = read(layers / (row["name"] + ".fits"))
        c = confidence(w)
        m = match(a - row["subtract"], c, row["sigma"])
        v = c * feather(c) / (row["noise"] ** 2)
        num[sl] += np.nan_to_num(m) * v
        wt[sl] += v
    return num, wt


def measure(layers, rows, shape, visits, camera, family):
    """Bias against distance from the border: distance, training bias, held-out bias, cells.

    visits: pointings whose layers are compared with everything else, as name parts."""
    profiles = []
    for group in visits:
        num, wt = stack(layers, [row for row in rows if group not in row["name"]], shape)
        for row in rows:
            name = row["name"]
            if group not in name or family(name) != camera:
                continue
            a, w, sl = read(layers / (name + ".fits"))
            c = confidence(w)
            m = match(a - row["subtract"], c, row["sigma"])
            d = distance(c, 11)
            ref = num[sl] / np.maximum(wt[sl], 1e-6)
            ok = (d < 66) & (wt[sl] * row["noise"] ** 2 > 0.1) & (c > 0.1) & np.isfinite(m)
            y, x = np.nonzero(ok)
            keep = (
                (x + sl[1].start > 80)
                & (x + sl[1].start < shape[1] - 80)
                & (y + sl[0].start > 80)
                & (y + sl[0].start < shape[0] - 80)
            )
            y, x = y[keep], x[keep]
            if len(y) < 300:
                continue
            delta = (m - ref)[y, x]
            levels = d[y, x]
            if (levels > 38).sum() < 250:
                continue
            delta -= np.median(delta[levels > 38])
            fold = (x // 64 + 2 * (y // 64)) % 5
            profiles.append(np.stack([levels, delta, fold], 1))
    if not profiles:
        return None
    sample = np.concatenate(profiles)
    result = []
    edges = [0, 2, 4, 6, 9, 13, 18, 24, 32, 38]
    for lo, hi in itertools.pairwise(edges):
        z = sample[(sample[:, 0] >= lo) & (sample[:, 0] < hi)]
        train = z[z[:, 2] != 0, 1]
        test = z[z[:, 2] == 0, 1]
        if min(len(train), len(test)) < 25:
            continue
        bias = np.median(train)
        err = np.median(test)
        result.append([float((lo + hi) / 2), float(bias), float(err), len(test)])
    return result
