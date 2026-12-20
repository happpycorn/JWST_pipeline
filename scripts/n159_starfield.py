"""Data-driven N159 spike extension and star-field cleanup on the linear working grid."""

import argparse
import shutil
import warnings
from pathlib import Path

import cv2 as cv
import n159_stars as ns
import numpy as np
from astropy.io import fits
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

SHAPE = (16170, 14957)
BANDS = ("F115W", "F140M", "F210M")
THETA = np.float32(np.r_[ns.ANGLES, ns.ANGLES + np.pi])
NAMES = ["Stars_L_before", "Stars_L_reshaped", "Stars_RGB", "Nebula_B_RGB"] + [
    b + "_Starless" for b in BANDS
]


def load(t, name):
    v = fits.getdata(t / (name + ".fits"), memmap=True)
    assert v.shape[-2:] == SHAPE
    return v


def micro(a):
    return np.multiply(a, 1e6, dtype=np.float32)


def detect(t, cat):
    a = load(t, "Stars_L_before")
    rows = []
    for y in range(0, len(a), 320):
        left = max(0, y - 12)
        p = np.nan_to_num(micro(a[left : y + 332]))
        g = cv.GaussianBlur(p, (5, 5), 0.78)
        bg = cv.GaussianBlur(p, (15, 15), 3)
        peaks = (
            (g == cv.dilate(g, np.ones((5, 5), "B"))) & (g > 2.2) & (g > 2 * bg + 0.45)
        )
        i, j = np.nonzero(peaks)
        keep = (
            (i + left >= y)
            & (i + left < y + 320)
            & (i > 7)
            & (i < len(p) - 8)
            & (j > 7)
            & (j < p.shape[1] - 8)
        )
        i, j = i[keep], j[keep]
        yy, xx = np.mgrid[-4:5, -4:5].astype("f")
        win = p[i[:, None, None] + yy.astype(int), j[:, None, None] + xx.astype(int)]
        r2 = xx**2 + yy**2
        ann = win[:, r2 >= 12]
        floor = np.median(ann, axis=1)
        excess = g[i, j] - floor
        sn = excess / (0.35 + 1.48 * np.median(abs(ann - floor[:, None]), axis=1))
        weight = np.maximum(win - floor[:, None, None], 0) * np.exp(-r2 / 7.0)
        weight /= np.maximum(weight.sum(axis=(1, 2), keepdims=True), 0.001)

        def m(v, weight=weight):
            return (weight * v).sum(axis=(1, 2))

        x0, y0 = m(xx), m(yy)
        u, v, h = m(xx * xx) - x0 * x0, m(yy * yy) - y0 * y0, m(xx * yy) - x0 * y0
        size = u + v
        asym = np.hypot(u - v, 2 * h) / np.maximum(size, 0.001)
        good = (
            (sn > 5)
            & (size > 0.48)
            & (size < 4.6)
            & (asym < 0.58)
            & (np.hypot(x0, y0) < 0.85)
        )
        rows.append(
            np.column_stack([j + x0, i + left + y0, excess, sn, size, asym])[good]
        )
    allstars = np.vstack(rows)
    dist, idx = cKDTree(cat[:, :2]).query(allstars[:, :2])
    sep = cKDTree(allstars[:, :2]).query(allstars[:, :2], k=2)[0][:, 1]
    isolated = (sep > 12) & (dist > np.maximum(24, 0.48 * cat[idx, 2]))
    print("detected", len(allstars), "isolated", sum(isolated), flush=True)
    for threshold in (6, 15, 40, 80, 160, 320, 640, 1200, 2500):
        match = allstars[:, 2] > threshold
        print(
            threshold,
            sum(match),
            sum(match & isolated),
            np.round(np.median(allstars[match, 4:], axis=0), 2),
            flush=True,
        )
    np.save(t / "peaks.npy", np.column_stack([allstars, sep, dist, isolated]))


def extend_catalog(t, cat):
    peaks = np.load(t / "peaks.npy")
    base = micro(load(t, "Stars_L_before"))
    extras = []
    for x, y, power, *_ in peaks[(peaks[:, 8] > 0) & (peaks[:, 2] > 80)]:
        x0, y0 = round(x) - 68, round(y) - 68
        if min(x0, y0) < 0:
            continue
        p = base[y0 : y0 + 137, x0 : x0 + 137]
        if p.shape != (137, 137) or not np.isfinite(p).all():
            continue
        traces = ns.profiles(p, x - x0, y - y0, 50)
        strength = np.median(traces[:3, 15:30], axis=1)
        if min(strength) < 1.8 or np.median(strength) < 5:
            continue
        rad = np.clip(20 * np.sqrt(np.median(strength)), 55, 148)
        extras.append([x, y, rad, *strength])
    print("additional", len(extras), flush=True)
    extra = np.array(extras).reshape(-1, 6)
    np.save(t / "all.npy", np.vstack([cat, extra]))


R = np.arange(24, 2080, 16, dtype="f")


def transverse(plane, cat):
    # 16-pixel bins, 8 positions along each ray. Compare the middle
    # with parallel tracks on BOTH sides, away from the central lobe.
    z = np.float32([-23, -19, -16, -3, -1, 1, 3, 16, 19, 23])[None, :, None]
    r = (R[:, None] + np.arange(-7, 9, 2, dtype="f")).reshape(1, 1, -1)
    c, s = np.cos(THETA)[:, None, None], np.sin(THETA)[:, None, None]
    dx, dy = c * r - s * z, s * r + c * z
    data = np.full((len(cat), 8, len(R)), np.nan, "f")
    for i, (x, y, rad, *_) in enumerate(cat):
        n = min(len(R), int((rad * 6 + 160) / 16))
        a = cv.remap(
            plane,
            (dx[:, :, : 8 * n] + np.float32(x)).reshape(-1, n * 8),
            (dy[:, :, : 8 * n] + np.float32(y)).reshape(-1, n * 8),
            cv.INTER_LINEAR,
            borderValue=np.nan,
        ).reshape(8, 10, n, 8)
        on = np.median(a[:, 3:7], axis=(1, 3))
        off = 0.5 * (
            np.median(a[:, :3], axis=(1, 3)) + np.median(a[:, 7:], axis=(1, 3))
        )
        data[i, :, :n] = on - off
    return data


def measure(t):
    cat = np.load(t / "all.npy")
    for band in BANDS:
        a = micro(load(t, band + "_Starless"))
        np.save(t / (band + ".npy"), transverse(a, cat))
        del a
        print("measured", band, flush=True)
    a = load(t, "Nebula_B_RGB")
    for k in (1, 2):
        np.save(t / f"B{k}.npy", transverse(micro(a[k]), cat))
        print("measured B", k, flush=True)


def robust(a, axis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(a, axis=axis)


def fit(t, nold):
    cat = np.load(t / "all.npy")
    raw = np.stack([np.load(t / (b + ".npy")) for b in BANDS])
    # The two halves must agree collectively. Never use a single bright
    # filament or a tangent field star to set a long arm.
    z = robust(raw, 0)
    strength = np.median(cat[:, 3:], axis=1)
    ref = cat[:, 2, None]
    near = (R >= 0.54 * ref) & (R <= 1.28 * ref)
    avg = robust(z[:, [0, 1, 2, 4, 5, 6]], 1)
    k = robust(np.where(near, avg * (R + 12) ** 2, np.nan), 1)
    agree = ((avg > 0.11) & near).sum(1) / near.sum(1)
    keep = (np.arange(len(k)) < nold) | (
        (k > 28 * strength)
        & (agree > 0.49)
        & (np.max(cat[:, 3:], axis=1) < 4 * strength)
        & (np.min(cat[:, 3:], axis=1) > 0.16 * strength)
    )
    k = np.clip(np.nan_to_num(k), 0, 180 * strength)
    k = 0.84 * k + 0.16 * 105 * strength
    pair = robust(np.where(near[:, None], z * (R + 12) ** 2, np.nan), 2)
    pair = np.nan_to_num(pair)
    q = np.clip(
        (pair[:, :3] + pair[:, 4:7]) * 0.5, 0.64 * k[:, None], 1.36 * k[:, None]
    )
    q = 0.6 * k[:, None] + 0.4 * q
    # End the model at the last supported radial interval, requiring
    # repeated evidence in neighbouring bins on opposite sides.
    good = ndi.uniform_filter1d((z > 0.08).astype("f"), 5, axis=2, mode="constant")
    confirmed = (
        (good[:, :3] > 0.39)
        & (good[:, 4:7] > 0.39)
        & ((good[:, :3] + good[:, 4:7]) > 1.05)
    )
    shared = ndi.uniform_filter1d((avg > 0.09).astype("f"), 5, axis=1, mode="constant")
    select = (
        confirmed & (shared[:, None, :] > 0.58) & (q[:, :, None] > 0.12 * (R + 12) ** 2)
    )
    lengths = np.max(np.where(select, R + 8, 0), axis=2)
    lengths = np.maximum(lengths, 0.56 * ref)
    lengths = np.where(keep[:, None], lengths, 0)
    np.savez(t / "model.npz", keep=keep, k=k, q=q, lengths=lengths)
    print("kept", sum(keep), "radius by group")
    for sl in [slice(0, 10), slice(0, 60), slice(60, nold), slice(nold, None)]:
        print(sl, np.percentile(lengths[sl][keep[sl]], [10, 50, 90, 100]))
    print("first", lengths[:5])
    return keep, k, q, lengths


def coords(x, y, angle, n, w):
    # Enumerate pixels in a narrow inclined strip without resampling the data.
    c, s = np.cos(angle), np.sin(angle)
    flip = abs(s) > abs(c)
    if flip:
        c, s, x, y = s, c, y, x
    along = np.arange(0, int(abs(c) * n) + w + 2) * int(np.sign(c)) + round(x)
    jj = np.arange(-int(w / abs(c)) - 1, int(w / abs(c)) + 2)[:, None] + np.rint(
        y + (along - x) * (s / c)
    ).astype(int)
    ii = np.broadcast_to(along, jj.shape)
    u, v = np.float32(ii - x), np.float32(jj - y)
    r, z = c * u + s * v, c * v - s * u
    if flip:
        ii, jj = jj, ii
    sel = (
        (r >= 4)
        & (r < n)
        & (abs(z) < w)
        & (ii >= 0)
        & (ii < SHAPE[1])
        & (jj >= 0)
        & (jj < SHAPE[0])
    )
    return jj[sel], ii[sel], r[sel], z[sel]


def smooth(x):
    z = np.clip(x, 0, 1)
    return z * z * (3 - 2 * z)


def remodel(t, nold):
    cat = np.load(t / "all.npy")
    peaks = np.load(t / "peaks.npy")
    model = np.load(t / "model.npz")
    keep, lengths, q = model["keep"], model["lengths"], model["q"]
    base = micro(load(t, "Stars_L_before"))
    adjusted = micro(load(t, "Stars_L_reshaped"))
    small = np.zeros_like(adjusted)
    sources = cat[keep, :3].copy()
    sources[:, 2] = (sources[:, 2] / 11) ** 2
    for j in np.flatnonzero(keep)[nold:]:
        x, y, r = cat[j, :3]
        # Same local halo and four-axis model as the original 599. Keep the
        # original centroid measurement if refinement is stable.
        if min(x, y, SHAPE[1] - x, SHAPE[0] - y) < 32:
            keep[j] = False
            continue
        cx, cy = ns.center(base, x, y)
        if np.hypot(cx - x, cy - y) > 0.85:
            keep[j] = False
            continue
        result = ns.transform(
            base,
            x,
            y,
            (r / 11) ** 2,
            output=adjusted,
            spikes=small,
            sources=sources,
            min_axis=1.35,
            median_axis=2.8,
        )
        if result is None:
            keep[j] = False
        else:
            cat[j, :2] = result[:2]
    adjusted += small
    del small, base
    print("refined", sum(keep), flush=True)
    # Compact stars. Work on isolated sources only. Preserve the central
    # samples, shifting no pixels, and leave the faint field alone.
    d, _ = cKDTree(cat[keep, :2]).query(peaks[:, :2])
    mild = (
        (peaks[:, 8] > 0)
        & (peaks[:, 2] > 15)
        & (peaks[:, 3] > 9)
        & (peaks[:, 5] < 0.34)
        & (d > 15)
    )
    selected = peaks[mild]
    dy, dx = np.mgrid[-5:6, -5:6]
    for start in range(0, len(selected), 1024):
        x, y, p = selected[start : start + 1024, :3].T[:, :, None, None]
        i = np.rint(x).astype(int) + dx
        j = np.rint(y).astype(int) + dy
        r = np.hypot(i - x, j - y)
        fac = (
            0.125
            * smooth((r - 1.55) / 1.85)
            * smooth((5.5 - r) / 1.8)
            * smooth((np.log(p) - 2.7) / 2.4)
        )
        adjusted[j, i] *= 1 - fac
    print("isolated", len(selected), flush=True)
    np.save(t / "isolated.npy", selected[:, :2])
    # Merge with the inner model by a pointwise maximum. No double
    # application at the join. Compact neighbours retain their cores.
    for j in np.flatnonzero(keep):
        x, y = cat[j, :2]
        for m, angle in enumerate(THETA):
            axis = m % 4
            if axis == 3:
                continue
            n = lengths[j, axis]
            if n < 45:
                continue
            yy, xx, r, z = coords(x, y, angle, n, 6)
            sigma = 0.81 + 0.00050 * r
            core = smooth((r - 10) / 22)
            fade = smooth((n - r) / (0.32 * n))
            value = (
                1.95
                * q[j, axis]
                / (r + 20) ** 2
                * core
                * fade
                * np.exp(-0.5 * (z / sigma) ** 2)
            )
            a = adjusted[yy, xx]
            adjusted[yy, xx] = np.maximum(a, value)
    np.savez(t / "accepted.npz", cat=cat, keep=keep)
    np.save(t / "newL.npy", adjusted)
    print("new luminance saved", flush=True)


def sky_profiles(t, band):
    # Limit the removable component by the common signal, each local
    # trace and the measured power. Do not erase the underlying texture.
    model = np.load(t / "model.npz")
    cat = np.load(t / "all.npy")
    q = model["q"]
    amp = np.column_stack((q, 0.12 * q.mean(axis=1)))
    cap = np.tile(amp, (1, 2))[:, :, None] / (R + 12) ** 2
    values = np.load(t / (band + ".npy"))
    if band == "B1":
        cap *= 0.50
    bounds = np.maximum(0.13, 1.85 * cap)
    v = np.clip(np.nan_to_num(values), -bounds, bounds)
    v = ndi.gaussian_filter1d(ndi.median_filter(v, (1, 1, 3)), 1.05, axis=2)
    combined = robust(v[:, [0, 1, 2, 4, 5, 6]], 1)
    shared = np.maximum(combined[:, None], 0)
    bilateral = np.maximum(0, 0.5 * (v + np.roll(v, 4, axis=1)))
    profile = 0.6 * np.maximum(v, 0) + 0.2 * bilateral + 0.20 * shared
    profile[:, [3, 7]] = (
        0.66 * np.maximum(v[:, [3, 7]], 0) + 0.34 * bilateral[:, [3, 7]]
    )
    profile = np.minimum(
        profile, np.minimum(1.60 * cap, np.maximum(v, 0) * 1.2 + 0.25 * shared)
    )
    if band.startswith("B"):
        # The old sky already had its bright-star cores interpolated.
        rad = cat[:, 2, None, None]
        profile *= np.where(rad >= 140, smooth((R / rad - 0.50) / 0.45), 1)
    return profile


def repair(t, plane, band):
    accepted = np.load(t / "accepted.npz")
    cat, keep = accepted["cat"], accepted["keep"]
    lens = np.load(t / "model.npz")["lengths"]
    profile = sky_profiles(t, band)
    for j in np.flatnonzero(keep):
        x, y, old = cat[j, :3]
        for m, angle in enumerate(THETA):
            axis = m % 4
            n = lens[j, axis] if axis < 3 else 0.69 * np.median(lens[j])
            if n < 51:
                continue
            n = max(n, old)
            yy, xx, r, z = coords(x, y, angle, n, 21)
            amp = np.interp(r, R, profile[j, m], right=0).astype("f")
            if band == "F210M":
                cross = 0.66 * np.exp(-0.5 * (z / 3.7) ** 2) + 0.41 * np.exp(
                    -0.5 * (z / 11) ** 2
                )
            else:
                width = 4.2 + np.minimum(0.002 * r, 1.45)
                cross = 0.82 * np.exp(-0.5 * (z / width) ** 2) + 0.23 * np.exp(
                    -0.5 * (z / 9.6) ** 2
                )
            fade = (
                smooth((r - 15) / 24)
                * smooth((n - r) / (0.18 * n))
                * smooth((21 - abs(z)) / 6)
            )
            delta = amp * cross * fade
            a = plane[yy, xx]
            plane[yy, xx] = a - np.minimum(delta, 0.72 * np.maximum(a, 0))
    return plane


def save(out, name, ref, planes, notes):
    h = fits.getheader(ref)
    h.remove("HISTORY", ignore_missing=True, remove_all=True)
    h["LAYER"] = name
    h["STRETCH"] = "NONE"
    h["HISTORY"] = "Proposal 5114 N159. Relative display layer. Not for photometry."
    for note in notes:
        h["HISTORY"] = note
    tmp = out / (name + ".part")
    with fits.StreamingHDU(str(tmp), h) as stream:
        for data in planes:
            for y in range(0, SHAPE[0], 256):
                stream.write(np.ascontiguousarray(data[y : y + 256], dtype="f"))
    tmp.replace(out / (name + ".fits"))
    print("wrote", name, flush=True)


def starfiles(t, out):
    a = np.load(t / "newL.npy", mmap_mode="r")
    hdr = t / "Stars_L_reshaped.fits"
    adj = load(t, "Stars_L_reshaped")
    old = load(t, "Stars_RGB")
    info = [
        "Native L. Bilateral main-axis extension from 3 shortwave bands.",
        "Modelled spikes. Local stellar wing reduction. No tone curve.",
    ]

    def native(sl):
        src = adj[sl].astype("f")
        return np.where(a[sl] == micro(src), src, a[sl] * 1.0e-6)

    def full():
        image = np.empty(SHAPE, "f")
        for y in range(0, len(a), 256):
            sl = slice(y, y + 256)
            image[sl] = native(sl)
        yield image

    save(out, "Stars_L", hdr, full(), info)

    def rgb():
        for plane in old:
            result = np.empty(SHAPE, "f")
            for y in range(0, len(a), 256):
                sl = slice(y, y + 256)
                p = plane[sl].astype("f")
                l = adj[sl].astype("f")
                v = native(sl)
                # Retain tint on the existing signal, with neutral extensions.
                f = np.divide(np.minimum(v, l), l, out=np.zeros_like(l), where=l > 0)
                result[sl] = p * np.minimum(f, 1) + np.maximum(v - l, 0)
            yield result

    save(
        out,
        "Stars_RGB",
        t / "Stars_RGB.fits",
        rgb(),
        info + ["Original RGB footprint and tint. Neutral new wings."],
    )


FIELDS = ["Continuum_115", "Continuum_300", "Continuum_462", "Excess_335"]


def core_clean(t):
    # Work before linear colour mixing. For bright stars allow an unaffected
    # longer-wave channel to guide the structure inside the blue arm.
    accepted = np.load(t / "accepted.npz")
    cat = accepted["cat"][accepted["keep"]]
    planes = [micro(fits.getdata(t / (name + ".fits"), memmap=True)) for name in FIELDS]
    offset = fits.getdata(t / "blue_display_offset.fits").astype("f")
    planes[0][:8080, :7472] -= cv.resize(offset, (7472, 8080))
    valid = np.isfinite(planes[0])
    for a in planes:
        np.nan_to_num(a, copy=False)
    for x, y, radius, *_ in cat:
        if radius < 95:
            continue
        cx, cy = (x - 0.5) / 2, (y - 0.5) / 2
        size = int(0.74 * radius) + 44
        j, i = max(0, int(cy) - size), max(0, int(cx) - size)
        region = np.s_[j : int(cy) + size + 1, i : int(cx) + size + 1]
        v = valid[region]
        yy, xx = np.indices(v.shape, dtype="f")
        xx -= cx - i
        yy -= cy - j
        r = np.hypot(xx, yy)
        cross = [
            abs(yy * np.float32(np.cos(a)) - xx * np.float32(np.sin(a)))
            for a in ns.ANGLES
        ]
        axis = np.minimum.reduce(cross[:3])
        # The fourth pair is shorter. The three strong axes have narrower
        # masks in the shortwave component and a gradual transition out.
        weight = smooth((radius - 90) / 65)
        centre = smooth((0.124 * radius - r) / (0.067 * radius))

        def mask(
            width, extent, r=r, axis=axis, cross=cross, centre=centre, radius=radius
        ):
            a = smooth((width - axis) / (0.55 * width)) * smooth(
                (extent * radius - r) / (0.21 * radius)
            )
            b = smooth((width - cross[3]) / (0.65 * width)) * smooth(
                (0.36 * radius - r) / (0.14 * radius)
            )
            return np.maximum.reduce((a, b, centre))

        blue = mask(8.4 + 0.007 * radius, 0.58)
        other = mask(10.0 + 0.013 * radius, 0.485)
        red = mask(8.0 + 0.014 * radius, 0.37)
        masks = [blue, other, red, other]

        def local(z, w, n):
            def blur(values):
                return cv.boxFilter(cv.boxFilter(values, -1, (n, n)), -1, (n, n))

            den = blur(w)
            return blur(z * w) / np.maximum(den, 0.00001), smooth(den / 0.12)

        b, m, red_signal, p = [a[region] for a in planes]
        for k, a in enumerate([b, m, red_signal, p]):
            arm = masks[k]
            w = (1 - arm) ** 3 * v
            # Interpolate the masked term only. The independently observed
            # red structure is used outside its own diffraction footprint.
            gas = red_signal
            ref = np.zeros_like(a)
            for scale in [max(49, int(0.215 * radius) | 1), 35, 17]:
                est, conf = local(a, w, scale)
                if k in (0, 1):
                    guide, u = local(gas, w, scale)
                    ratio = np.clip(gas / np.maximum(guide, 0.001) - 1, -0.45, 0.75)
                    est *= 1 + (0.48 if k == 0 else 0.69) * ratio * u * (1 - red)
                if scale == max(49, int(0.215 * radius) | 1):
                    ref = est
                else:
                    ref += conf * (est - ref)
            a += weight * arm * (ref - a)
    for name, data in zip(FIELDS, planes):
        data[~valid] = np.nan
        np.save(t / (name + ".npy"), data)
    print("updated inner diffraction profiles", flush=True)


def nebula(t):
    core_clean(t)
    b, m, r, p = [np.load(t / (name + ".npy"), mmap_mode="r") for name in FIELDS]
    # Use the original B weights. Same 2x2 sampling and the same footprint.
    for i in [2, 1, 0]:
        if i == 2:
            data = 0.85 * (b / 12) + 0.29 * (m / 15) + 0.04 * (r / 34)
        if i == 1:
            data = 0.43 * (p / 40) + 0.16 * (r / 34) + 0.43 * (m / 15) + 0.27 * (b / 12)
        if i == 0:
            data = 1.10 * (p / 40) + 0.41 * (r / 34) + 0.05 * (m / 15)
        a = np.empty(SHAPE, "f")
        a[:, :-1] = cv.resize(np.nan_to_num(data) * 10, (SHAPE[1] - 1, SHAPE[0]))
        a[:, -1] = np.nan
        a[~np.isfinite(load(t, "Nebula_B_RGB")[i])] = np.nan
        if i:
            a = repair(t, a, "B" + str(i))
        np.save(t / f"newB{i}.npy", a)
        del a
        print("new sky channel", i, flush=True)


def skyfile(t, out):
    planes = (np.load(t / f"newB{i}.npy", mmap_mode="r") * 1.0e-6 for i in range(3))
    save(
        out,
        "Nebula_B_RGB",
        t / "Nebula_B_RGB.fits",
        planes,
        [
            "Unstretched palette B, RGB, 2x2 components on native grid.",
            "Inner masked estimates, directional residuals attenuated.",
            "Original blue display offset retained. See README.md.",
        ],
    )


def check(t, out, nold):
    model = np.load(t / "model.npz")
    oldcat = np.load(t / "all.npy")
    accepted = np.load(t / "accepted.npz")
    cat, keep = accepted["cat"], accepted["keep"]
    lens = model["lengths"]
    rows = np.column_stack([cat[:, :3], np.arange(len(cat)) < nold, lens, model["q"]])
    np.savetxt(
        out / "spikes.csv",
        rows[keep],
        delimiter=",",
        fmt="%.6f",
        header="x_zero,y_zero,reference_px,prior_star,extent_5_px,extent_65_px,extent_125_px,q5,q65,q125",
    )
    isolated = np.load(t / "isolated.npy")
    np.savetxt(
        out / "isolated.csv",
        isolated,
        delimiter=",",
        fmt="%.5f",
        header="x_zero,y_zero",
    )
    print(
        "All detected compact peaks, isolated corrections, original, final",
        len(np.load(t / "peaks.npy")),
        len(isolated),
        nold,
        keep.sum(),
    )
    # Recheck with different sampling from the fit, using six rays and
    # comparison tracks at +/-20 pixels and at two unrelated orientations.
    top = oldcat[:60]
    r = (
        top[:, 2, None, None, None, None, None]
        * np.linspace(1.15, 1.95, 145)[None, None, None, None, :, None]
    )
    angles = np.radians(
        np.array([5.15, 65.15, 125.15, 185.15, 245.15, 305.15])[None, :]
        + np.array([0, 18, 42])[:, None]
    )[None, :, :, None, None, None]
    o = (
        np.arange(-4, 5)[None, None, None, None, None, :]
        + np.array([-20, 0, 20])[None, None, None, :, None, None]
    )
    x = np.rint(
        top[:, 0, None, None, None, None, None]
        + r * np.cos(angles)
        - o * np.sin(angles)
    ).astype("i")
    y = np.rint(
        top[:, 1, None, None, None, None, None]
        + r * np.sin(angles)
        + o * np.cos(angles)
    ).astype("i")
    for key in ("old B", "new B", "old L", "new L"):
        if key == "old B":
            a = micro(load(t, "Nebula_B_RGB")[2])
        elif key == "old L":
            a = micro(load(t, "Stars_L_reshaped"))
        else:
            a = np.load(t / ("newB2.npy" if key == "new B" else "newL.npy"))
        z = a[y, x]
        m = robust(z, -1)
        delta = m[:, :, :, 1] - 0.5 * (m[:, :, :, 0] + m[:, :, :, 2])
        d = robust(delta, (2, 3))
        print(
            key,
            "1.15 to 1.95 R median net contrast (axis, +18, +42 deg), count above control tracks",
            np.round(robust(d, 0), 5),
            sum(d[:, 0] > np.max(d[:, 1:], axis=1)),
            flush=True,
        )
        if key == "old L":
            u, v = np.rint(cat[keep, :2]).astype(int).T
            centers = a[v, u]
            ii, jj = np.rint(isolated).astype(int).T
            mids = a[jj, ii]
        if key == "new L":
            print(
                "matched exact centers (prior/new/isolated)",
                sum(a[v, u][:nold] == centers[:nold]),
                sum(a[v, u][nold:] == centers[nold:]),
                sum(mids == a[jj, ii]),
            )
        del a


def protect(t):
    # Protect all compact peaks including close neighbours. Combine by max,
    # not multiplication, so overlapping protection does not add flux.
    cat = np.load(t / "accepted.npz")
    pts = np.vstack([np.load(t / "peaks.npy")[:, :2], cat["cat"][cat["keep"], :2]])
    xi, yi = np.rint(pts).astype(int).T
    new = np.load(t / "newL.npy")
    old = micro(load(t, "Stars_L_reshaped"))
    w = np.zeros(SHAPE, "B")
    dy, dx = np.mgrid[-4:5, -4:5]
    for lo in range(0, len(pts), 4096):
        x, y = pts[lo : lo + 4096].T[:, :, None, None]
        i, j = np.rint(x).astype(int) + dx, np.rint(y).astype(int) + dy
        p = np.uint8(255 * smooth((3.65 - np.hypot(i - x, j - y)) / 2.1) + 0.5)
        np.maximum.at(w, (j, i), p)
    for y in range(0, len(new), 256):
        sl = slice(y, y + 256)
        val = new[sl]
        val += np.float32(w[sl] / 255.0) * (old[sl] - val)
        val[w[sl] == 255] = old[sl][w[sl] == 255]
    assert np.array_equal(new[yi, xi], old[yi, xi], equal_nan=True)
    np.save(t / "newL.npy", new)
    print("protected", len(pts), flush=True)


def run(d, t, out):
    cv.setNumThreads(5)
    t.mkdir(parents=True)
    out.mkdir(parents=True)
    src = d / "16_N159_linear"
    for name in NAMES:
        source = src / "Bands" if name.endswith("_Starless") else src
        shutil.copyfile(source / (name + ".fits"), t / (name + ".fits"))
    for name in FIELDS:
        shutil.copyfile(src / "Components" / (name + ".fits"), t / (name + ".fits"))
    shutil.copyfile(
        d / "15_N159_color/blue_display_offset.fits", t / "blue_display_offset.fits"
    )
    cat = np.loadtxt(d / "14_N159_stars/spikes.csv", delimiter=",")
    detect(t, cat)
    extend_catalog(t, cat)
    measure(t)
    fit(t, len(cat))
    remodel(t, len(cat))
    protect(t)
    starfiles(t, out)
    nebula(t)
    skyfile(t, out)
    check(t, out, len(cat))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "cache", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.root, args.cache, args.out)
