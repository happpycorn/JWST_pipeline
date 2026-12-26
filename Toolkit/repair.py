"""Repair detector defects and missing borders of signed layers. Stars are not touched.

Find the defects of a band once and keep them as FIX (value), ALPHA (share of FIX) and
CODE (reason). `repair` applies them to any later version of the band, denoised or not.

Order of preference: drop the one exposure group that disagrees (Toolkit.groups), take an
official mosaic of the same exposures, average well-measured neighbors, and only outside
the coverage predict from the other bands.
"""

import json
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

from Toolkit.color import smoothstep

RIM = 7  # Pixels around a gap that set its level.
FULL, END, RING = 4, 11, 17  # Pixels from a filled gap: full repair, its end, comparison.
CODES = {
    1: "one exposure group dropped, value from the others",
    2: "low-weight or empty pixels, weighted mean of neighbors",
    3: "dark streak or lone-exposure cosmic ray in one band only, mean of neighbors",
    4: "disk damaged by the denoiser around an empty pixel, original value",
    5: "second mosaic of the same exposures",
    6: "ESTIMATE from other bands, no data in this band",
    7: "ESTIMATE by smooth continuation, no data",
    8: "spike of a star outside the frame, model from the group difference subtracted",
}


# --- frames and small tools ---------------------------------------------------


def resample(a, w, ref, shape, shift):
    """Move a signed image with WCS w onto the grid `ref`. Gaps stay NaN, never filled.

    shift: position error of the image in pixels of `ref`, added before sampling.
    """
    ok = np.isfinite(a)
    near = cv2.blur(ok.astype("f4"), (5, 5))
    mean = cv2.blur(np.where(ok, a, 0).astype("f4"), (5, 5)) / np.maximum(near, 1e-6)
    solid = np.where(ok, a, mean).astype("f4")
    out = np.empty(shape, "f4")
    for j in range(0, shape[0], 256):
        y, x = np.mgrid[j : min(j + 256, shape[0]), 0 : shape[1]]
        sky = ref.pixel_to_world_values(x + shift[0], y + shift[1])
        u, v = (q.astype("f4") for q in w.world_to_pixel_values(*sky))
        z = cv2.remap(solid, u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
        m = cv2.remap(ok.astype("f4"), u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        out[j : j + 256] = np.where(m > 0.999, z, np.nan)
    return out


def blur(a, s):
    return cv2.GaussianBlur(np.asarray(a, "f4"), (0, 0), s, borderType=cv2.BORDER_REFLECT)


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def grow(mask, r):
    return cv2.dilate(mask.astype("uint8"), disk(r)) > 0


def around(a, size=15, soft=0.05):
    """Median background. Values pass through 8-bit asinh, good to a few percent."""
    z = np.arcsinh(np.nan_to_num(a) / soft)
    lo, hi = (float(v) for v in np.percentile(z[::7, ::7], (0.01, 99.9)))
    q = np.uint8(np.clip((z - lo) / (hi - lo), 0, 1) * 255 + 0.5)
    q = blur(cv2.medianBlur(q, size), 1.5) / 255
    return (soft * np.sinh(q * (hi - lo) + lo)).astype("f4")


def neighbors(a, w, scales=(1.2, 2.5, 5, 10)):
    """Weighted mean of nearby pixels at the smallest scale that has support."""
    out = np.full(a.shape, np.nan, "f4")
    value = np.where(w > 0, np.nan_to_num(a) * w, 0).astype("f4")
    solid = (w > 0).astype("f4")
    for s in scales:
        near = blur(solid, s) > 0.25
        use = np.isnan(out) & near
        out[use] = (blur(value, s) / np.maximum(blur(w, s), 1e-20))[use]
    return out


def enclosed(gap, limit=400):
    """Small gaps that do not reach the frame edge."""
    label, stats = cv2.connectedComponentsWithStats(gap.astype("uint8"), connectivity=8)[1:3]
    x, y, w, h, area = stats.T
    good = area <= limit
    good &= (x > 0) & (y > 0) & (x + w < gap.shape[1]) & (y + h < gap.shape[0])
    good[0] = False
    return good[label]


def distance(mask):
    """Pixels to the nearest uncovered pixel. The frame edge is not a border."""
    p = np.pad(mask.astype("uint8"), 1, mode="edge")
    return cv2.distanceTransform(p, cv2.DIST_L2, 5)[1:-1, 1:-1]


def noise(a, w, med):
    """Robust local grain. Near bright sources it includes real structure."""
    rough = np.where(w > 0, np.abs(np.nan_to_num(a) - med), 0)
    return np.maximum(1.4826 * around(rough, 31, 0.02), 0.01)


def quiet(other):
    """True where a second band shows no compact source, so nothing real can be lost."""
    med = around(other)
    z = np.where(np.isfinite(other), blur(np.nan_to_num(other), 1) - med, 0)
    grain = np.maximum(1.4826 * around(np.abs(z), 31, 0.02), 0.005)
    return cv2.dilate(z / grain, disk(4)) < 3.3


def bins(a, k=8):
    h, w = (n // k * k for n in a.shape)
    return a[:h, :w].reshape(h // k, k, w // k, k).mean((1, 3))


def carry(d, good):
    """Extend a difference beyond its support. It fades to zero with distance."""
    out = np.zeros(d.shape, "f4")
    for s in (40, 10):
        rest = np.where(good, d - out, 0)
        out += blur(rest, s) / (blur(good, s) + 0.1)
    return out


def extend(a, good):
    """Smooth continuation for a corner that no band covers."""
    out = neighbors(a, good.astype("f4"), (4, 8, 16, 32, 64, 128))
    return blur(out, 3)


# --- gaps filled from a second mosaic of the same exposures -------------------


def fill(a, other, reach=RIM):
    """Return the filled layer, a marker map and one record per gap."""
    gap = (~np.isfinite(a)).astype("uint8")
    n, label, stats, _ = cv2.connectedComponentsWithStats(gap, connectivity=8)
    out, marker, rows = a.copy(), np.zeros(a.shape, "uint8"), []
    high, wide = a.shape
    kernel = np.ones((2 * reach + 1,) * 2, "uint8")
    for k in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[k])
        if x == 0 or y == 0 or x + w == wide or y + h == high:
            continue  # Open to the frame edge, so not enclosed by data.
        s = np.s_[max(0, y - reach) : y + h + reach, max(0, x - reach) : x + w + reach]
        inside = label[s] == k
        rim = cv2.dilate(inside.astype("uint8"), kernel) > 0
        rim &= np.isfinite(a[s]) & np.isfinite(other[s])
        todo = inside & np.isfinite(other[s])
        if rim.sum() < 40 or not todo.any():
            continue
        d = (a[s] - other[s])[rim]
        step = float(np.median(d))
        out[s][todo] = other[s][todo] + step
        marker[s][todo] = 1
        rows.append(
            {
                "x": x + w // 2,
                "y": y + h // 2,
                "pixels": int(todo.sum()),
                "left": int(area - todo.sum()),
                "offset": step,
                "rim_scatter": float(1.4826 * np.median(abs(d - step))),
                "rim_level": float(np.median(a[s][rim])),
                "peak": float(out[s][todo].max()),
            }
        )
    return out, marker, rows


def crown(a, hole):
    """Extend a bright core over a small hole with a quadratic in log flux.

    A Gaussian mean suits blank sky but leaves a dent in a bright peak. This follows the
    slope of the 5 px rim.
    """
    out = a.copy()
    rim = cv2.dilate(hole.astype("uint8"), np.ones((11, 11), "uint8")) > 0
    rim &= ~hole & np.isfinite(a) & (np.nan_to_num(a) > 0)
    v, u = np.nonzero(hole)
    cy, cx = v.mean(), u.mean()

    def terms(mask):
        y, x = np.nonzero(mask)
        y, x = (y - cy) / 10, (x - cx) / 10
        return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=1)

    fit = np.linalg.lstsq(terms(rim), np.log(a[rim]), rcond=None)[0]
    out[hole] = np.exp(terms(hole) @ fit)
    return out


def mend(a, marker, other, level=0.0):
    """Blend the dimmed rims of filled cores into the second mosaic.

    Outlier rejection that emptied a core also lowered some pixels around it. The second
    mosaic takes over a few pixels beyond the gap and fades out, matched on a ring that was
    never touched. Returns the layer and the changed pixels. Estimated cores stay.
    """
    out, changed = a.copy(), np.zeros(a.shape, bool)
    join = cv2.dilate((marker > 0).astype("uint8"), np.ones((5, 5), "uint8"))
    n, label, stats, _ = cv2.connectedComponentsWithStats(join, connectivity=8)
    for k in range(1, n):
        x, y, w, h = (int(v) for v in stats[k][:4])
        s = np.s_[max(0, y - RING) : y + h + RING, max(0, x - RING) : x + w + RING]
        hole = (label[s] == k) & (marker[s] > 0)
        far = cv2.distanceTransform((~hole).astype("uint8"), cv2.DIST_L2, 5)
        near = far <= RING
        if (marker[s][near] == 2).any() or not np.isfinite(other[s][near] + a[s][near]).all():
            continue
        ring = near & (far > END) & (marker[s] == 0)
        if ring.sum() < 40 or np.median(a[s][ring]) < level:
            continue
        step = np.median((a[s] - other[s])[ring])
        t = np.clip((END - far) / (END - FULL), 0, 1)
        t = t * t * (3 - 2 * t)
        # A hole can sit inside another gap's fade, so start from the current state.
        out[s] = out[s] + t * (other[s] + step - out[s])
        changed[s] |= t > 0
    return out, changed


def finish_cores(a, marker, rows, half=40):
    """Close what `fill` left open in bright cores. `marker` becomes 2, an estimate."""
    for row in rows:
        if row["left"]:
            s = np.s_[
                max(0, row["y"] - half) : row["y"] + half,
                max(0, row["x"] - half) : row["x"] + half,
            ]
            hole = ~np.isfinite(a[s])
            a[s] = crown(a[s], hole)
            marker[s][hole] = 2
            row["estimated_peak"] = float(a[s][hole].max())


def cores(fix, empty, level=10.0):
    """Close empty pixels in bright star cores without the dent of a plain mean."""
    n, label, stats, middle = cv2.connectedComponentsWithStats(
        empty.astype("uint8"), connectivity=8
    )
    done = np.zeros(fix.shape, bool)
    for k in range(1, n):
        if stats[k, 4] > 200:
            continue
        x, y = (round(v) for v in middle[k])
        s = np.s_[max(0, y - 20) : y + 20, max(0, x - 20) : x + 20]
        hole = label[s] == k
        rim = grow(hole, 2) & ~hole & ~empty[s]
        if hole.sum() and rim.sum() > 6 and np.median(fix[s][rim]) > level:
            part = np.where(empty[s], np.nan, fix[s])
            filled = crown(part, hole)
            top = 3 * np.max(fix[s][rim])
            fix[s][hole] = np.minimum(filled[hole], top)
            done[s] |= hole
    return done


def specks(a, w, calm):
    """Low-weight pixels and single hot or dark pixels, replaced by their neighbors.

    calm: True where other bands show no compact source. Returns the layer and the mask.
    """
    have = np.isfinite(a)
    solid = cv2.morphologyEx(w, cv2.MORPH_CLOSE, disk(8))
    low = enclosed(~have) | (have & enclosed((w < 0.2 * solid) & (solid > 0), 5000))
    z = np.nan_to_num(a)  # Single hot or dark pixels, sharper than any source.
    dot = z - cv2.medianBlur(z, 5)
    grain = np.maximum(1.4826 * around(np.abs(dot), 31, 0.02), 0.01)
    sharp = (np.abs(dot) > 7 * grain) & (np.abs(dot) > 0.7 * np.abs(z - around(z)))
    low |= have & sharp & (calm | (dot < 0))
    near = neighbors(a, np.where(low | ~have, 0, 1).astype("f4"))
    return np.where(low, near, a), low


def compare(a, official):
    """Hot and dark pixels plus open gaps, from an official mosaic where it differs.

    Returns the layer, the reason codes and the number of compact defects.
    """
    d = np.where(np.isfinite(a) & np.isfinite(official), a - official, np.nan)
    ok = np.isfinite(d)
    mid = float(np.median(d[ok]))
    z = np.uint8(np.clip((np.where(ok, d, mid) - mid) / 1.6 + 0.5, 0, 1) * 255 + 0.5)
    base = blur(cv2.medianBlur(z, 21), 4) / 255 * 1.6 - 0.8 + mid
    off = np.nan_to_num(d - base)
    rough = np.abs(off)
    sigma = 1.25 * blur(np.minimum(rough, 5 * np.median(rough)), 12)
    level = around(a)
    sharp = np.nan_to_num(a) - level
    calm = np.nan_to_num(official + base) - level
    # On bright emission a small width or position mismatch explains part of the difference.
    o = np.where(np.isfinite(official), official + base, level).astype("f4")
    slope = np.hypot(cv2.Sobel(o, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(o, cv2.CV_32F, 0, 1) / 8)
    sigma = np.hypot(sigma, 0.35 * slope + 0.35 * np.abs(o - blur(o, 1.5)) + 0.015 * np.abs(o))
    seed = ok & (rough > 6 * sigma) & (np.abs(calm) < 0.35 * np.abs(sharp)) & (sharp * off > 0)
    part = grow(seed, 2) & ok & (rough > 2 * sigma)
    hot = grow(part, 1) & ok & (np.nan_to_num(a) < 20)
    fix, code = np.nan_to_num(a), np.zeros(a.shape, "uint8")
    fix[hot], code[hot] = (official + base)[hot], 5
    gap = ~np.isfinite(a)
    # The official mosaic turns bright or dark along its own border, so stop short of it.
    use = gap & (distance(np.isfinite(official)) > 8)
    offset = carry(np.where(ok, d - mid, 0), ok) + mid
    fix[use], code[use] = (official + offset)[use], 5
    rest = gap & ~use
    if rest.any():
        clean = distance(~rest) > 4
        fix[rest] = neighbors(level, clean.astype("f4"), (24, 48, 96))[rest]
        code[rest] = 7
    return fix.astype("f4"), code, int(cv2.connectedComponents(hot.astype("uint8"))[0] - 1)


# --- estimates outside the coverage -------------------------------------------


def predict(y, guides, good, reach=120, k=8, pull=0.02):
    """Local linear relation between bands, pulled to one relation for faint light."""
    x = [np.ones(y.shape, "f4")] + [blur(np.nan_to_num(g), 1.5) for g in guides]
    n = len(x)
    mass = bins(good.astype("f4"), k)
    cells = [bins(np.where(good, p, 0), k) / np.maximum(mass, 1e-3) for p in x]
    goal = bins(np.where(good, np.nan_to_num(y), 0), k) / np.maximum(mass, 1e-3)
    g = np.where(mass > 0.6, 1 / (0.1**2 + (0.2 * cells[1]) ** 2), 0)
    faint = (g > 0) & (goal < 1.5)
    m = np.stack([c[faint] for c in cells], 1) * np.sqrt(g[faint])[:, None]
    base = np.linalg.lstsq(m, goal[faint] * np.sqrt(g[faint]), rcond=None)[0]
    miss = goal - sum(b * c for b, c in zip(base, cells))
    left, right = np.empty((*g.shape, n, n)), np.empty((*g.shape, n))
    for i in range(n):
        right[..., i] = blur(g * cells[i] * miss, reach / k)
        for j in range(n):
            left[..., i, j] = blur(g * cells[i] * cells[j], reach / k)
    scale = (m**2).sum(0) / faint.sum()
    left += np.diag(pull * np.maximum(scale, 1e-6))
    extra = np.linalg.solve(left, right[..., None])[..., 0]
    out = np.zeros(y.shape, "f4")
    for i in range(n):
        c = cv2.resize((extra[..., i] + base[i]).astype("f4"), y.shape[::-1])
        out += c * x[i]
    return out, base


def cover(blue, v, i, width):
    """Fill the missing corners of a band and retire the biased border of its coverage.

    v, i: complete bands next to it in wavelength. width: border in pixels, ignored below
    the first value and with full weight above the second.

    Returns the full image, the share of the estimate and the relation used. The
    estimate holds only structure seen in v and i.
    """
    have = np.isfinite(blue)
    solid = cv2.morphologyEx(np.pad(have, 9, mode="edge").astype("uint8"), cv2.MORPH_CLOSE, disk(4))
    depth = distance(solid[9:-9, 9:-9] > 0)
    good = have & (depth > width[1])
    v = np.minimum(v, 3 * np.abs(i) + 0.5)  # Bleed trails exist in v only.
    model, base = predict(blue, (v, i), good)
    good &= ~grow(np.nan_to_num(v) > 2.5, 12)  # Star wings differ, so carry sky only.
    both = np.isfinite(v) & np.isfinite(i)
    limit = 0.5 + 0.5 * np.abs(model)
    model += carry(np.clip(np.nan_to_num(blue) - model, -limit, limit), good & both)
    keep = np.where(have, smoothstep((depth - width[0]) / (width[1] - width[0])), 0)
    out = np.where(have, blue, 0) * keep + model * (1 - keep)
    return out.astype("f4"), (1 - keep).astype("f4"), base


def trusted(raw, fix, code):
    """Repaired layer without the open gaps and the unreliable pixels along them."""
    gap = ~np.isfinite(raw) & (code == 0)
    gap |= distance(~gap) < 5
    return np.where(gap, np.nan, fix)


def complete(fix, code, mine, guide):
    """Fill the open gaps of `mine` in place: from the guide band, else by continuation.

    mine, guide: results of `trusted` for the two bands. Returns a report.
    """
    info = {}
    good = np.isfinite(mine) & np.isfinite(guide)
    gap = ~np.isfinite(mine)
    seen = gap & np.isfinite(guide)
    if seen.any():
        depth = distance(np.isfinite(mine))
        good &= depth > 8
        model, base = predict(mine, (guide,), good)
        model += carry(np.clip(np.nan_to_num(mine) - model, -0.5, 0.5), good)
        fix[seen], code[seen] = model[seen], 6
        info["relation"] = base.tolist()
    rest = gap & ~seen
    fix[rest], code[rest] = extend(fix, ~rest)[rest], 7
    return info


# --- files --------------------------------------------------------------------


def save(folder, band, fix, alpha, code, info, less=None):
    folder.mkdir(parents=True, exist_ok=True)
    head = fits.Header({"FILTER": band})
    for k, text in CODES.items():
        head[f"CODE{k}"] = (int((code == k).sum()), "pixels")
        head["HISTORY"] = f"CODE {k}: {text}"
    used = alpha > 0
    planes = {"FIX": np.where(used, fix, 0).astype("f4"), "ALPHA": alpha.astype("f4"), "CODE": code}
    hdus = [fits.PrimaryHDU(header=head)]
    if less is not None:
        planes["LESS"] = less
        code[(code == 0) & (less > 0)] = 8
    for name, z in planes.items():
        level = {} if z.dtype == np.uint8 else {"quantize_level": 0}
        hdus.append(fits.CompImageHDU(z, name=name, compression_type="GZIP_2", **level))
    fits.HDUList(hdus).writeto(folder / f"{band}.fits", overwrite=True)
    info = info | {CODES[k]: int((code == k).sum()) for k in CODES if (code == k).any()}
    (folder / f"{band}.json").write_text(json.dumps(info, indent=2))
    print(band, json.dumps(info), flush=True)


def repair(image, band, masks):
    """Repaired copy of any version of a band. masks: folder written by `save`."""
    with fits.open(Path(masks) / f"{band}.fits") as h:
        fix, alpha = h["FIX"].data, h["ALPHA"].data
        less = h["LESS"].data if "LESS" in h else None
        use = alpha > 0
        out = np.array(image, "f4")
        old = np.where(np.isfinite(out[use]), out[use], fix[use])
        out[use] = old + alpha[use] * (fix[use] - old)
    if less is not None:
        out -= less
    return out


def apply(path, band, masks, dest):
    """Write a repaired band file with the reason of every change in REPAIR."""
    with fits.open(path) as h:
        hdu = next(x for x in h if x.data is not None and x.data.ndim == 2)
        a, head, first = hdu.data.astype("f4"), hdu.header.copy(), hdu is h[0]
    out = repair(a, band, masks)
    code = fits.getdata(Path(masks) / f"{band}.fits", "CODE")
    for key in ("CHECKSUM", "DATASUM", "EXTNAME", "XTENSION", "PCOUNT", "GCOUNT"):
        head.remove(key, ignore_missing=True)
    head["HISTORY"] = "Detector defects repaired (Toolkit.repair)."
    head["HISTORY"] = "REPAIR codes 6 and 7 are estimates, not observations."
    for k, text in CODES.items():
        head["HISTORY"] = f"REPAIR {k}: {text}"
    note = fits.ImageHDU(code, name="REPAIR")
    if first:
        seen = np.isfinite(out).astype("uint8")
        hdus = [fits.PrimaryHDU(out, head), fits.ImageHDU(seen, name="FOOTPRINT"), note]
    else:
        hdus = [fits.PrimaryHDU(), fits.ImageHDU(out, head, name="DISPLAY"), note]
    fits.HDUList(hdus).writeto(dest, overwrite=True, checksum=True)
