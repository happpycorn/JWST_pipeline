"""Restack single chips from the flagged exposures, to judge noise and rejection."""

import json

import cv2
import numpy as np
from astropy.io import fits

from telescopes.hst.combine import feather, match, noise
from telescopes.hst.edges import stack
from telescopes.hst.measure import confidence, read
from telescopes.hst.project import deposit, good_pixels, planes, registration

REJECTED = 4096  # DQ bit that AstroDrizzle sets on cosmic rays.


def parts(name):
    key, chip = name.rsplit("_", 1)
    return key, int(chip)


def records(groups, key):
    return json.loads((groups / f"{key}/projected.json").read_text())


def half_difference(groups, layers, rows, total, grid):
    """Half the difference of two exposure pairs, weighted like the mosaic of `rows`.

    Both halves share one rejection mask, so this only measures noise.
    """
    shape = grid.shape
    den = np.zeros(shape, "f4")
    diff = np.zeros_like(den)
    count = np.zeros_like(den)
    for row in rows:
        name = row["name"]
        key, chip = parts(name)
        exposures = records(groups, key)[chip - 1]["exposures"]
        assert len(exposures) == 4
        bits = json.loads((groups / f"{key}/run.json").read_text())["params"]["final_bits"]
        w = grid.registered(registration(groups, key))
        _, wt, sl = read(layers / (name + ".fits"))
        c = confidence(wt)
        weight = c * feather(c) / row["noise"] ** 2
        pair = []
        mass = []
        for ids in ((0, 2), (1, 3)):
            out = planes(shape)
            for idx in ids:
                e = exposures[idx]
                with fits.open(groups / f"{key}/{e['file']}") as h:
                    good = good_pixels(h["DQ", chip].data, bits)
                    good &= np.isfinite(h["SCI", chip].data)
                    deposit(out, h, chip, good, w, e, idx + 1)
            sci, wh, _ = out
            pair.append(match(sci[sl], wh[sl] / wh.max(), row["sigma"]))
            mass.append(wh[sl].copy())
        np.testing.assert_allclose(mass[0] + mass[1], wt, atol=0.01, rtol=1e-5)
        d = (pair[0] - pair[1]) * 0.5
        center = np.nanmedian(d[c > 0.8])
        usable = np.isfinite(d)
        diff[sl] += np.where(usable, d - center, 0) * weight
        den[sl] += weight * usable
        count[sl] += weight
        print(name, round(float(center), 4), round(float(np.nanstd(d)), 4), flush=True)
    np.testing.assert_allclose(count, total, rtol=2e-6)
    valid = (total > 0) & (den > 0.98 * total)
    return np.divide(diff, den, out=np.full_like(diff, np.nan), where=valid)


def relaxed_layer(groups, originals, name, grid, limit=2.6):
    """One chip with weak rejected samples put back.

    Only samples that were good in the original file, carry no other flag and lie within
    `limit` counts of the sky. originals: folder of the untouched exposures.
    """
    key, chip = parts(name)
    w = grid.registered(registration(groups, key))
    out = planes(grid.shape)
    bits = json.loads((groups / f"{key}/run.json").read_text())["params"]["final_bits"]
    allowed = 65535 - int(bits)
    for i, e in enumerate(records(groups, key)[chip - 1]["exposures"], 1):
        with fits.open(groups / f"{key}/{e['file']}") as h:
            a = h["SCI", chip].data.astype("f4") - e["sky"]
            dq = h["DQ", chip].data.astype("uint16")
            raw = fits.getdata(originals / e["file"], "DQ", chip).astype("uint16")
            good = (dq & allowed) == 0
            assert not np.any(good & ((raw & allowed) != 0))
            back = ((dq & allowed) == REJECTED) & ((raw & allowed) == 0) & (abs(a) < limit)
            deposit(out, h, chip, good | back, w, e, i)
    return out[:2]


def relax(groups, originals, layers, rows, a, total, grid, chosen):
    """Mosaic `a` with the layers for which `chosen(name)` restacked by `relaxed_layer`.

    The other layers set the level of each new one. Weights and coverage stay."""
    base, ww = stack(layers, [r for r in rows if not chosen(r["name"])], grid.shape)
    base /= np.maximum(ww, 1e-10)
    trial = a.copy()
    log = {}
    for row in rows:
        name = row["name"]
        if not chosen(name):
            continue
        old, wt, sl = read(layers / (name + ".fits"))
        c = confidence(wt)
        share = c * feather(c) / row["noise"] ** 2 / np.maximum(total[sl], 1e-12)
        sci, mass = relaxed_layer(groups, originals, name, grid)
        z = match(sci[sl], confidence(mass[sl]), row["sigma"])
        old = match(old - row["subtract"], c, row["sigma"])
        mask = (ww[sl] > 0.4) & (c > 0.55)
        ok = mask & (cv2.blur(mask.astype("f4"), (23, 23)) > 0.85)
        ref = base[sl]
        valid = ok & (ref < np.percentile(ref[ok], 90))
        offset = np.median((z - ref)[valid])
        z -= offset
        trial[sl] += np.where(wt > 0, z - old, 0) * share
        use = (c > 0.75) & np.isfinite(old)
        log[name] = {"offset": float(offset), "noise": [noise(old, use), noise(z, use)]}
        print(name, log[name], flush=True)
    assert np.array_equal(np.isfinite(a), np.isfinite(trial))
    return trial, log


def recenter(layers, rows, a, w, trial, chosen):
    """Take the broad level change of the restacked layers out again."""
    out = trial.copy()
    offsets = []
    for row in rows:
        if not chosen(row["name"]):
            continue
        _, wt, sl = read(layers / (row["name"] + ".fits"))
        c = confidence(wt)
        share = c * feather(c) / row["noise"] ** 2 / np.maximum(w[sl], 1.0e-10)
        interior = cv2.blur((wt > 0).astype("f4"), (97, 97)) > 0.97
        ok = interior & (share > 0.06)
        diff = np.where(ok, (trial[sl] - a[sl]) / np.maximum(share, 0.06), 0)
        den = cv2.blur(ok.astype("f4"), (35, 35))
        center = np.median((cv2.blur(diff, (35, 35)) / np.maximum(den, 0.01))[den > 0.8])
        offsets.append(float(center))
        out[sl] -= share * center
    return out, offsets
