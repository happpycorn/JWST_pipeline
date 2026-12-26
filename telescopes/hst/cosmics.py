"""Remove cosmic rays that survived in short stacks.

Two-exposure stacks keep some hits. Each exposure is drizzled alone and compared with
all the others. A compact peak that the others should show, but do not, is masked in
that exposure only, so its value comes from the remaining data.
"""

import json

import cv2
import numpy as np
from astropy.io import fits

from telescopes.hst.project import chips, layer, registration

SNR = 5.0
GUARD = 110  # Pixels around very bright stars where only small hits are masked.
BRIGHT = 100.0  # Compact peak that marks such a star, in mosaic units.
SMALL = 80  # Pixels, about one grown cosmic ray.
RATIO = 0.35  # Real stars agree between exposures far better than this.


def compact(a):
    """Signed high-pass image, NaN outside the data."""
    ok = np.isfinite(a)

    def gauss(s):
        mass = cv2.GaussianBlur(ok.astype("f4"), (0, 0), s)
        value = cv2.GaussianBlur(np.where(ok, a, 0).astype("f4"), (0, 0), s)
        return value / np.maximum(mass, 1e-4)

    return np.where(ok, gauss(1.0) - gauss(5.0), np.nan).astype("f4")


def noise(z):
    """Local robust sigma on 20 px cells."""
    h, w = (n // 20 for n in z.shape)
    cells = np.abs(z[: h * 20, : w * 20]).reshape(h, 20, w, 20)
    cells = cells.transpose(0, 2, 1, 3).reshape(h, w, 400)
    with np.errstate(all="ignore"):
        s = 1.4826 * np.median(np.nan_to_num(cells, nan=0), axis=2)
        full = np.isfinite(cells).mean(2) > 0.8
    typical = np.median(s[full]) if full.any() else 1.0
    s = np.where(full, np.maximum(s, 0.5 * typical), typical).astype("f4")
    s = cv2.medianBlur(s, 3)
    return cv2.resize(s, z.shape[::-1], interpolation=cv2.INTER_LINEAR)


def hits(z, s, others):
    """Mask peaks of z that the inverse-variance mean of the others lacks."""
    top = np.zeros(z.shape, "f4")
    mass = np.zeros_like(top)
    for a, b in others:
        ok = np.isfinite(a)
        weight = np.where(ok, 1 / b**2, 0)
        top += np.where(ok, a, 0) * weight
        mass += weight
    known = mass > 0
    mean = np.where(known, top / np.maximum(mass, 1e-12), 0)
    total = np.sqrt(s**2 + np.where(known, 1 / np.maximum(mass, 1e-12), 0))
    peak = np.nan_to_num(z)
    # Let a reference star sit one pixel away before calling it absent.
    near = cv2.dilate(mean.astype("f4"), np.ones((3, 3), "uint8"))
    bad = known & (peak - near > SNR * total) & (near < RATIO * peak)
    core = bad.astype("uint8")
    # Grow into the wings while they still exceed the reference.
    grown = cv2.dilate(core, np.ones((7, 7), "uint8")) > 0
    wing = grown & known & (peak - near > 1.0 * total)
    mask = ((core > 0) | wing).astype("uint8")
    return cv2.dilate(mask, np.ones((3, 3), "uint8")) > 0


def beside_stars(maps):
    """Pixels within GUARD of a very bright resolved core in any exposure."""
    core = np.zeros(maps[0][0].shape, "uint8")
    for z, _ in maps:
        core |= (np.nan_to_num(z) > BRIGHT).astype("uint8")
    # A lone bright pixel can be a cosmic ray, so ask for a resolved core.
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((3, 3), "uint8"))
    if not core.any():
        return core > 0
    return cv2.distanceTransform(1 - core, cv2.DIST_L2, 5) < GUARD


def guard(mask, maps):
    """Drop large masked areas near bright stars. They are spikes or bleeding."""
    near = beside_stars(maps)
    n, label, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    drop = np.zeros(n, bool)
    drop[np.unique(label[near & mask])] = True
    drop &= stats[:, cv2.CC_STAT_AREA] > SMALL
    drop[0] = False
    return mask & ~drop[label]


def impossible(z, s, red):
    """Mask F555W peaks far bluer than any star (F814W / F555W is at least 0.19).

    Hot pixels repeat in exposures that share one pointing, and only the color gives
    them away. Large areas are kept: they may be nebulae.
    """
    peak = np.nan_to_num(z)
    near = cv2.dilate(np.nan_to_num(red), np.ones((3, 3), "uint8"))
    core = np.isfinite(red) & (peak > 6 * s) & (near < 0.12 * peak)
    mask = cv2.dilate(core.astype("uint8"), np.ones((5, 5), "uint8"))
    _, label, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = stats[:, cv2.CC_STAT_AREA] <= 2 * SMALL
    keep[0] = False
    return keep[label]


def exposures(groups, key, grid, source="registration"):
    """Every chip of every exposure: layer name, exposure number, image and weight."""
    meta = json.loads((groups / f"{key}/run.json").read_text())
    w = grid.registered(registration(groups, key, source))
    for chip in chips(meta):
        for k, entry in enumerate(meta["inputs"]):
            one = {**meta, "inputs": [entry]}
            # Only a true single keeps the detector-frame search it had before.
            alone = len(meta["inputs"]) == 1
            sci, wt, ctx, _ = layer(groups, key, one, chip, w, grid.shape, single=alone)
            ok = (wt > 0) & (ctx > 0) & np.isfinite(sci)
            if ok.any():
                yield f"{key}_{chip}", k, np.where(ok, sci, np.nan), np.where(ok, wt, 0)


def clean(data, layers, dest, red=None, repeated=()):
    """Rewrite the layers of `data` (from `exposures`) without the hits. Returns a report.

    layers: Folder of the old layers, for the cutout and a check. dest: Folder. red: cleaned F814W
    mosaic, to find hot pixels in F555W groups whose name holds a part in `repeated`.
    """
    maps = []
    for *_, a, _ in data:
        z = compact(a)
        maps.append((z, noise(z)))
    masks = []
    for i, (z, s) in enumerate(maps):
        others = [m for j, m in enumerate(maps) if j != i]
        masks.append(guard(hits(z, s, others), maps))
    if red is not None:
        red = compact(red)
        near = beside_stars([*maps, (red, None)])
        for i, row in enumerate(data):
            if any(part in row[0] for part in repeated):
                # Saturated F814W cores make real stars look too blue.
                masks[i] |= impossible(*maps[i], red) & ~near
    report = {}
    for name in sorted({row[0] for row in data}):
        use = [i for i, row in enumerate(data) if row[0] == name]
        report[name] = rebuild(layers, dest, name, [(*data[i][1:], masks[i]) for i in use])
        print(name, json.dumps(report[name]), flush=True)
    return report


def rebuild(layers, dest, name, frames):
    """Weighted mean of the unmasked exposures of one layer."""
    with fits.open(layers / (name + ".fits")) as h:
        head, old = h[0].header.copy(), h[0].data.astype("f4")
    y, x = head["YSTART"], head["XSTART"]
    sl = np.s_[y : y + old.shape[0], x : x + old.shape[1]]
    num, raw = np.zeros(old.shape), np.zeros(old.shape)
    wt, full = np.zeros(old.shape), np.zeros(old.shape)
    ctx = np.zeros(old.shape, "uint8")
    for k, a, b, mask in frames:
        a, b, cut = np.nan_to_num(a[sl]), b[sl], mask[sl]
        raw += a * b
        full += b
        keep = np.where(cut, 0, b)
        num += a * keep
        wt += keep
        ctx |= ((keep > 0) * (1 << k)).astype("uint8")
    same = np.isfinite(old) & (full > 0)
    replay = np.abs(raw[same] / full[same] - old[same])
    sci = np.where(wt > 0, num / np.maximum(wt, 1e-12), np.nan)
    head["HISTORY"] = "Cosmic rays masked by exposure comparison."
    hdus = [
        fits.PrimaryHDU(sci.astype("f4"), head),
        fits.ImageHDU(wt.astype("f4"), name="WHT"),
        fits.ImageHDU(ctx, name="CTX"),
    ]
    out = dest.new(name + ".fits")
    fits.HDUList(hdus).writeto(out, checksum=True, overwrite=True)
    masks = [mask for *_, mask in frames]
    return {
        "hits": [cv2.connectedComponents(m.astype("uint8"))[0] - 1 for m in masks],
        "masked_fraction": [float(m[sl].mean()) for m in masks],
        "emptied_pixels": int(((full > 0) & (wt == 0)).sum()),
        "replay_p999": float(np.percentile(replay, 99.9)),
    }
