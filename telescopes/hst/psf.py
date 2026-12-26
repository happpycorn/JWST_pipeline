"""Star widths of the same objects in different cameras, before and after matching."""

import itertools

import numpy as np
from scipy.optimize import least_squares

from telescopes.hst.combine import match
from telescopes.hst.measure import confidence, read

Y, X = np.mgrid[-7:8, -7:8].reshape(2, -1).astype(float)
OUT = X**2 + Y**2 >= 34
IN = X**2 + Y**2 <= 5


def fit(patch):
    """Elliptical Gaussian on a plane: width in arcsec, axis ratio, center, S/N."""
    a = patch.ravel().astype(float)
    if not np.isfinite(a).all():
        return None
    a -= np.median(a[OUT])
    peak = a[IN].max()
    if peak <= 0 or peak < 4 * np.std(a[OUT]):
        return None
    a /= peak

    def fun(p, jac=False):
        amp, cx, cy, u, v, r, b, dx, dy = p
        x = X - cx
        y = Y - cy
        z = np.exp(np.clip(-0.5 * (u * x * x + v * y * y + 2 * r * x * y), -90, 5))
        signal = amp * z
        if jac:
            return np.stack(
                [
                    z,
                    signal * (u * x + r * y),
                    signal * (v * y + r * x),
                    -0.5 * signal * x * x,
                    -0.5 * signal * y * y,
                    -signal * x * y,
                    np.ones_like(z),
                    X,
                    Y,
                ],
                1,
            )
        return signal + b + dx * X + dy * Y - a

    solution = least_squares(
        fun,
        [1, 0, 0, 0.42, 0.42, 0, 0, 0, 0],
        jac=lambda p: fun(p, True),
        method="lm",
        max_nfev=35,
    )
    amp, x, y, u, v, r = solution.x[:6]
    ev = np.linalg.eigvalsh([[u, r], [r, v]])
    if ev[0] <= 0 or not solution.success or not 0.55 < amp < 2 or np.hypot(x, y) > 2.0:
        return None
    minor, major = 2.355 / np.sqrt(ev[::-1])
    sn = amp / np.std(solution.fun)
    if major / minor > 1.7 or minor < 1.05 or major > 7 or sn < 6:
        return None
    return np.array([np.sqrt(minor * major) * 0.05, minor / major, x, y, sn])


def phot(a, ref, sl, weight=None, limit=1800):
    out = {}
    for idx, (u, v) in enumerate(ref[:limit]):
        i, j = round(u) - sl[1].start, round(v) - sl[0].start
        if not (9 < i < a.shape[1] - 10 and 9 < j < a.shape[0] - 10):
            continue
        patch = np.s_[j - 7 : j + 8, i - 7 : i + 8]
        if weight is not None and np.mean(weight[patch]) < 0.65:
            continue
        s = fit(a[patch])
        if s is not None:
            out[idx] = s
    return out


def pairs(layers, rows, ref, family):
    """Widths of common objects by camera pair: index, two raw and two matched widths.

    rows: layers of a finished mosaic with their smoothing. ref: reference positions.
    """
    records = {}
    for row in rows:
        name = row["name"]
        a, wt, sl = read(layers / (name + ".fits"))
        c = confidence(wt)
        before = phot(a, ref, sl, c)
        after = phot(match(a, c, row["sigma"]), ref, sl, c)
        for k in sorted(set(before) & set(after)):
            records.setdefault(k, []).append([name, *before[k].tolist(), *after[k].tolist()])
    out = {}
    for idx, seen in records.items():
        for a, b in itertools.combinations(sorted(seen, key=lambda r: family(r[0])), 2):
            if np.hypot(a[8] - b[8], a[9] - b[9]) > 1.0:
                continue
            key = family(a[0]) + "-" + family(b[0])
            out.setdefault(key, []).append([idx, a[1], b[1], a[6], b[6]])
    return out


def calibrate(pairs, base="WF"):
    """Width variance to add per camera so that it agrees with `base`, in arcsec squared.

    Uses even object numbers only, so odd ones can check it."""
    out = {base: 0.0}
    for key, rows in pairs.items():
        if not key.endswith("-" + base) or key == f"{base}-{base}":
            continue
        v = np.array(rows)
        train = v[v[:, 0] % 2 == 0]
        if len(train) < 6:
            continue
        delta = np.median(train[:, 3] ** 2 - train[:, 4] ** 2)
        out[key.split("-")[0]] = float(
            np.clip(delta * len(train) / (len(train) + 6), -0.006, 0.010)
        )
    return out


def adjust(est, b, par, family):
    """Correct the widths of one filter in place."""
    for name, (w, n) in list(est.items()):
        if name.startswith(b):
            eff = np.sqrt(max(0.01, w**2 + par.get(family(name), 0) / 0.05**2))
            est[name] = (float(eff), n)
