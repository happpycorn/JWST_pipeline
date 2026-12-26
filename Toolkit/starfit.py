"""Remove stars: PSF models with wings to 60 arcsec, then StarNet, then a smooth repair.

The bright-star list has x, y (bottom-up grid pixels), ref (about 400 for the brightest and
100 for the faintest) and 1 in an optional fourth column for a star off the mosaic, which
is fitted from its long spikes alone.
"""

import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2 as cv
import numpy as np
import tifffile
from astropy.io import fits
from scipy.ndimage import binary_fill_holes, map_coordinates
from scipy.optimize import least_squares

import config

from . import layers
from .native import kernel as native_kernel


@dataclass(frozen=True)
class Setup:
    grid: Path  # Band files with stars.
    psf: Path  # Stamps and far wings from Toolkit.psf.
    work: Path
    level: dict  # Band to sky pedestal and unit, which set the contrast StarNet sees.
    angle: float  # From the PSF model to the grid, anticlockwise in the bottom-up array.
    pix: float  # Grid pixel in arcsec.
    native: dict = field(default_factory=dict)  # Detector pixel, where it is not the grid's.
    # (bands or None for all, options of remove_ray) for stars too far off for the model.
    rays: tuple = ()


def blur(a, s):
    return cv.GaussianBlur(a, (0, 0), s)


def taper(x):
    u = np.clip(x, 0, 1)
    return u * u * (3 - 2 * u)


def read(s, band):
    """Pixels in the working unit of the band, zero where nothing was observed."""
    a, good, head = layers.read(s.grid / f"{band}.fits")
    zero, unit = s.level[band]
    return np.where(good, (np.nan_to_num(a) - zero) / unit, 0).astype("f4"), good, head


def smooth(obs, wt):
    """N159 display.smooth: keep obs where wt is low, fill from the surroundings where high."""
    levels = [(obs, wt * 4.0)]
    for _ in range(6):
        v, t = levels[-1]
        c = 1 / (t + 1)
        sums = cv.pyrDown(c)
        levels.append((cv.pyrDown(v * c) / sums, (1 / sums - 1).clip(0) * 0.25))
    f = None
    for v, t in levels[::-1]:
        f = v.copy() if f is None else cv.pyrUp(f, dstsize=v.shape[::-1])
        conf = t / (1 + t)
        start = v * (1 - conf)
        for _ in range(16):
            cv.blur(f, (3, 3), dst=f)
            f *= conf
            f += start
    return f


def fit_band(im, good, model, kernel, rel, cat, native, pix, angle):
    """Rows of id, u, v, dx, dy, angle, scale, amplitude, improvement, reliability."""
    n, cen = int(6.8 / pix), (len(model) - 1) / 2
    yy, xx = np.mgrid[-n : n + 1, -n : n + 1].astype("f")
    rad = np.hypot(xx, yy) * pix
    turn = np.rad2deg(np.arctan2(yy, xx)) - angle
    delta = np.minimum(abs(turn % 60 - 30), abs((turn + 90) % 180 - 90))
    dist = rad * np.sin(np.deg2rad(delta))
    pad = 2 * n
    big = cv.copyMakeBorder(im, pad, pad, pad, pad, cv.BORDER_CONSTANT, value=0)
    seen = cv.copyMakeBorder(good.astype("u1"), pad, pad, pad, pad, cv.BORDER_CONSTANT, value=0) > 0
    soft = max(0.18, 1.5 * native) / pix

    def at(p, x, y):
        t = np.deg2rad(p[2])
        c, s = np.cos(t) * p[3], np.sin(t) * p[3]
        return c * (x - p[0]) + s * (y - p[1]) + cen, -s * (x - p[0]) + c * (y - p[1]) + cen

    def fit(i):
        """N159 fitted one ring per star; here the ring with the best agreement is kept."""
        rows = [r for r in (ring(i, r1) for r1 in (1.25, 2.1, 3.1, 4.1)) if r is not None]
        return max(rows, key=lambda r: r[-2]) if rows else None

    def ring(i, r1):
        x, y, ref = cat[i, :3]
        u, v = int(round(x)), int(round(y))
        if not (-n < u < im.shape[1] + n and -n < v < im.shape[0] + n):
            return None
        rect = np.s_[v + pad - n : v + pad + n + 1, u + pad - n : u + pad + n + 1]
        a, valid = big[rect], seen[rect]
        near = blur(valid.astype("f"), soft)
        r0 = min(np.clip(0.0028 * ref, 0.28, 1.22), 0.45 * r1)
        use = np.flatnonzero((rad > r0) & (rad < r1) & (dist < 0.34) & valid & (near > 0.993))
        if len(use) < 45:
            return None
        if len(use) > 1050:
            use = np.random.default_rng(i).choice(use, 1050, replace=False)
        tx, ty = xx.ravel()[use].astype(float), yy.ravel()[use].astype(float)
        wt = (rad.ravel()[use] ** 1.72).astype(float)
        val = (a - blur(a, soft) / np.maximum(near, 0.1)).ravel()[use] * wt
        noise = np.percentile(abs(val), 70) + 1e-7

        def template(p):
            px, py = at(p, tx, ty)
            return map_coordinates(kernel, [py, px], order=1, output=float) * wt

        p0 = np.array([x - u, y - v, angle, rel], float)
        best, seed = -np.inf, p0
        for dy in (-2.0, 0.0, 2.0):
            for dx in (-2.0, 0.0, 2.0):
                q = p0 + [dx, dy, 0, 0]
                m = template(q)
                score = (val.clip(-noise * 3, noise * 3) @ m) / (np.linalg.norm(m) + 1e-13)
                if score > best:
                    best, seed = score, q
        m = template(seed)
        amp = noise / (np.percentile(abs(m), 70) + 1e-15)
        guess = np.clip((val.clip(-noise * 6, noise * 6) @ m) / (m @ m + 1e-25) / amp, 0.01, 6.0)
        lim = np.array([3.8, 3.8, 0.8, 0.014 * rel])
        opt = least_squares(
            lambda t: (template(t) * amp * t[-1] - val) / noise,
            np.r_[seed, guess],
            bounds=(np.r_[p0 - lim, 0], np.r_[p0 + lim, 12]),
            loss="soft_l1",
            f_scale=0.82,
            max_nfev=20,
        )
        sol = opt.x
        sol[-1] *= amp

        def cost(q):
            return np.mean(np.sqrt(1 + (q / noise) ** 2) - 1)

        gain = 1 - cost(val - template(sol) * sol[-1]) / max(1e-12, cost(val))
        return [i, u, v, *sol, gain, float(taper((gain - 0.012) / 0.16))]

    with ThreadPoolExecutor(4) as pool:
        return np.array([r for r in pool.map(fit, range(len(cat))) if r is not None])


def fit_far(im, good, wide, x0, y0, native, pix, angle, reach=(3.0, 48.0)):
    """Place a star whose core is off the mosaic from its long spikes alone.

    x0, y0 come from where the spike ridges cross, which agrees to 3 px between bands.
    Also returns the measured/modelled spike ratio against radius for each of the rays.
    """
    yy, xx = np.mgrid[0 : im.shape[0], 0 : im.shape[1]].astype("f")
    dx, dy = xx - x0, yy - y0
    r = np.hypot(dx, dy) * pix
    turn = np.rad2deg(np.arctan2(dy, dx)) - angle
    off = r * np.sin(np.deg2rad(abs(turn % 60 - 30)))
    soft = 0.45 / pix * native / pix
    near = blur(good.astype("f"), soft)
    # Point sources along the spikes are far from the median of their surroundings.
    use = np.flatnonzero((r > reach[0]) & (r < reach[1]) & (abs(off) < 1.4) & good & (near > 0.95))
    use = np.random.default_rng(1).choice(use, min(60000, len(use)), replace=False)
    val = (im - blur(im, soft) / np.maximum(near, 0.1)).ravel()[use]
    kern = wide - blur(wide, soft)
    cen, tx, ty, rr = len(wide) // 2, xx.ravel()[use], yy.ravel()[use], r.ravel()[use]
    wt = np.minimum(rr, 20.0)
    val = val * wt
    noise = np.percentile(abs(val), 70)

    def template(p):
        t = np.deg2rad(p[2])
        c, s = np.cos(t) * p[3], np.sin(t) * p[3]
        u, v = tx - p[0], ty - p[1]
        return map_coordinates(kern, [-s * u + c * v + cen, c * u + s * v + cen], order=1) * wt

    best = None
    for sx in np.arange(-3, 3.1, 1.5):
        for sy in np.arange(-3, 3.1, 1.5):
            for a in (angle - 0.15, angle, angle + 0.15):
                m = template([x0 + sx, y0 + sy, a, 1.0])
                sc = (val.clip(-4 * noise, 4 * noise) @ m) / (np.linalg.norm(m) + 1e-12)
                if best is None or sc > best[0]:
                    best = (sc, [x0 + sx, y0 + sy, a, 1.0], m)
    amp = max(1e-9, (val.clip(-6 * noise, 6 * noise) @ best[2]) / (best[2] @ best[2]))
    p0 = np.r_[best[1], 1.0]
    opt = least_squares(
        lambda t: (template(t) * amp * t[4] - val) / noise,
        p0,
        loss="soft_l1",
        f_scale=0.8,
        x_scale=[1, 1, 0.05, 0.002, 0.2],
        max_nfev=30,
        bounds=(p0 - [4, 4, 0.3, 0.004, 0.98], p0 + [4, 4, 0.3, 0.004, 30]),
    )
    ray = np.floor((turn.ravel()[use] % 360) / 60).astype(int)
    edges = np.array([3, 6, 9, 13, 18, 24, 32, 48.0])
    rays = {}
    for i in range(6):
        on = ray == i
        if on.sum() < 500:
            continue
        # Distortion moves each ray by a few pixels, so every ray gets its own registration.
        start = opt.x
        turned = least_squares(
            lambda t: (template(t)[on] * amp * t[4] - val[on]) / noise,
            start,
            loss="soft_l1",
            f_scale=0.8,
            x_scale=[1, 1, 0.05, 0.002, 0.2],
            max_nfev=25,
            bounds=(
                start - [6, 6, 0.25, 0.006, 0.9 * start[4]],
                start + [6, 6, 0.25, 0.006, 3 * start[4]],
            ),
        ).x
        m = template(turned) * amp * turned[4]
        ratio = np.ones(len(edges) - 1)
        for j in range(len(ratio)):
            q = on & (rr >= edges[j]) & (rr < edges[j + 1])
            if q.sum() < 150:
                ratio[j] = ratio[j - 1] if j else 1
                continue
            g = 1.0
            for _ in range(12):  # soft L1 weights: field stars on a ray must not raise it
                e = val[q] - g * m[q]
                t = 1 / np.sqrt(1 + (e / (0.8 * noise)) ** 2)
                g = (t * val[q]) @ m[q] / ((t * m[q]) @ m[q] + 1e-12)
            ratio[j] = np.clip(g, 0.1, 1.6)
        rays[i] = (*turned[:4], amp * turned[4], ratio)
    return rays, (edges[:-1] + edges[1:]) / 2


def check_cores(im, good, model, rows, rel):
    """Drop fits that disagree with a star's own unsaturated core, and weak ones without a core."""
    n = 6
    yy, xx = np.mgrid[-n : n + 1, -n : n + 1].astype("f")
    cen = (len(model) - 1) / 2
    for row in rows:
        u, v = int(row[1]), int(row[2])
        x, y = (xx - float(row[3])) * rel + cen, (yy - float(row[4])) * rel + cen
        disk = np.hypot(xx, yy) < n
        inside = n <= u < im.shape[1] - n and n <= v < im.shape[0] - n
        seen = good[v - n : v + n + 1, u - n : u + n + 1][disk].mean() if inside else 0
        if seen > 0.97:
            a = im[v - n : v + n + 1, u - n : u + n + 1]
            t = cv.remap(model, x.astype("f"), y.astype("f"), cv.INTER_LINEAR)
            flux = (a[disk] - np.median(a[~disk])).sum() / (t[disk] - np.median(t[~disk])).sum()
            if row[7] > 2 * flux:
                row[7], row[9] = max(flux, 0), 1.0
        elif row[8] < 0.25:
            row[9] = 0.0
    return rows


def add_wings(out, model, stars, pix):
    """Add the far model of each star: x, y, 2 x 2 matrix, flux."""
    model, stars = (np.ascontiguousarray(a, "f4") for a in (model, stars))
    call = native_kernel("wings", "add")
    reach = np.float32(60) / np.float32(pix)
    shape = (*out.shape, model.reshape(-1), len(model), stars.reshape(-1), len(stars))
    call(out.reshape(-1), *shape, reach)


def model_band(field, im, good, cat, band):
    """All stars of one band, and the part that comes from the far model."""
    native = field.native.get(band, field.pix)
    pix, psf_dir, work = field.pix, field.psf, field.work
    mod, h = fits.getdata(psf_dir / f"{band}_psf.fits", header=True)
    rel, det = pix / h["PIXELSCL"], h["PIXELSCL"] * 2
    # Pixel area of the detector, in the oversampled frame, and flux per grid pixel.
    model = blur(mod.astype("f"), 0.48 * det / h["PIXELSCL"]) * rel**2
    kernel = model - blur(model, max(0.18, 1.5 * native) / h["PIXELSCL"])
    near = cat[cat[:, 3] == 0] if cat.shape[1] > 3 else cat
    rows = fit_band(im, good, model, kernel, rel, near, native, pix, field.angle)
    rows = check_cores(im, good, model, rows, rel)
    np.savetxt(
        work / f"{band}.csv",
        rows,
        delimiter=",",
        header="id,x,y,dx,dy,angle,scale,amplitude,improvement,reliability",
    )
    n, cen = int(5.9 / pix), (len(mod) - 1) / 2
    yy, xx = np.mgrid[-n : n + 1, -n : n + 1].astype("f")
    pad = 4 * n
    inner = np.zeros((im.shape[0] + 2 * pad, im.shape[1] + 2 * pad), "f")
    sure = rows[rows[:, -1] > 0.85]
    angle, scale = np.median(sure[:, 5:7], axis=0)
    stars = []
    for i, u, v, dx, dy, ang, sc, amp, _, conf in rows:
        if conf * amp <= 0:
            continue
        a = np.deg2rad(ang)
        c, s = float(np.cos(a) * sc), float(np.sin(a) * sc)
        x, y = xx - float(dx), yy - float(dy)
        patch = cv.remap(model, c * x + s * y + cen, -s * x + c * y + cen, cv.INTER_LINEAR)
        j, k = int(v) + pad, int(u) + pad
        inner[j - n : j + n + 1, k - n : k + n + 1] += (
            patch * float(conf * amp) * (1 - taper((np.hypot(x, y) * pix - 3.7) / 1.7))
        )
        # Far from the star a small error in the fitted angle or scale would grow.
        a = np.deg2rad(angle + 0.045 * np.tanh((ang - angle) / 0.045))
        s = (scale + 0.004 * np.tanh((sc - scale) / 0.004)) * h["PIXELSCL"] / pix
        c, r = np.cos(a) * s, np.sin(a) * s
        stars.append([u + dx, v + dy, c, r, -r, c, conf * amp])
    inner = inner[pad:-pad, pad:-pad].copy()
    wide = fits.getdata(psf_dir / f"{band}_wide.fits").astype("f")
    r = np.arange(len(wide), dtype="f") * pix - len(wide) // 2 * pix
    dist = np.hypot(r[:, None], r[None])
    wide *= taper((dist - 3.7) / 1.7) * taper((60.0 - dist) / 5.0)
    wide *= rel**2 / 4  # psf.far_wings scales to detector pixels, the stamp here to grid pixels
    wings = np.zeros_like(inner)
    stars = np.ascontiguousarray(stars, dtype="f")
    add_wings(wings, wide, stars, pix)
    # Rows with a fourth column of 1 are off the mosaic: the wide model carries them whole.
    for x, y in cat[cat[:, 3] > 0, :2] if cat.shape[1] > 3 else ():
        full = blur(fits.getdata(psf_dir / f"{band}_wide.fits").astype("f"), 0.7)
        rays, mid = fit_far(im - inner - wings, good, full, x, y, native, pix, field.angle)
        q = np.arange(len(full), dtype="f") * pix - len(full) // 2 * pix
        full = np.ascontiguousarray(full * taper((60.0 - np.hypot(q[:, None], q[None])) / 5.0))
        v, u = np.mgrid[0 : im.shape[0], 0 : im.shape[1]].astype("f")
        r = np.hypot(u - x, v - y) * pix
        sector = (np.rad2deg(np.arctan2(v - y, u - x)) - field.angle) % 360 / 60
        del u, v
        for i, (px, py, turn, s, amp, ratio) in rays.items():
            c, t = np.cos(np.deg2rad(turn)) * s, np.sin(np.deg2rad(turn)) * s
            far = np.zeros_like(wings)
            add_wings(far, full, np.float32([[px, py, c, t, -t, c, amp]]), pix)
            wings += far * (sector.astype(int) == i) * np.interp(r, mid, ratio).astype("f")
            print(
                band,
                "ray",
                i,
                np.round([px, py, turn, s, amp], 3).tolist(),
                np.round(ratio, 2).tolist(),
                flush=True,
            )
    print(
        band,
        len(rows),
        "fits,",
        len(sure),
        "sure, angle",
        round(angle, 3),
        "scale",
        round(scale / rel, 4),
        "median shift",
        np.round(np.median(sure[:, 1:3] + sure[:, 3:5] - near[sure[:, 0].astype(int), :2], 0), 3),
        flush=True,
    )
    return inner + wings, wings


def guard(im, good, model, wings):
    """N159 clean(): subtract, never below 42% of the backdrop, and fill where unsure."""
    valid = good.astype("f")

    def coarse(z):
        size = (z.shape[1] // 8, z.shape[0] // 8)
        return cv.resize(
            blur(cv.resize(z, size, interpolation=cv.INTER_AREA), 52 / 8), z.shape[::-1]
        )

    wt = valid / (1 + model**2)
    bg = np.maximum(0.08, np.sinh(coarse(np.arcsinh(im) * wt) / np.maximum(coarse(wt), 1e-6)))
    sub = im - 0.97 * model + 0.06 * wings
    w = np.minimum((1 - valid) * 2e6 + (0.47 * model / (bg + 0.08)) ** 2, 1e8)
    sub = np.maximum(np.maximum(sub, np.minimum(im, 0.42 * bg)), -0.25)
    return np.sinh(smooth(np.arcsinh(sub), w))


def subtract(s, stars, bands):
    """Fit and subtract the listed stars. Writes the model and the guarded residual."""
    s.work.mkdir(parents=True, exist_ok=True)
    cat = np.loadtxt(stars, delimiter=",", ndmin=2, comments="#")
    for band in bands:
        im, good, _ = read(s, band)
        model, wings = model_band(s, im, good, cat, band)
        np.save(s.work / f"{band}_model.npy", model)
        np.save(s.work / f"{band}_pre.npy", guard(im, good, model, wings).astype("f4"))


def encode(a):
    return np.uint16(np.clip(65535 * (0.052 + 0.175 * np.arcsinh(a)) + 0.5, 0, 65535))


def decode(a):
    return np.sinh((a.astype("f") / 65535 - 0.052) / 0.175)


def starnet(work, name, img):
    """Run StarNet v2, a Windows program, on a 16-bit picture."""
    src, dst = work / f"{name}_in.tif", work / f"{name}_out.tif"
    dst.unlink(missing_ok=True)
    tifffile.imwrite(src, img, photometric="rgb", metadata=None, rowsperstrip=1)
    win = [
        subprocess.check_output(["wslpath", "-w", str(p)], text=True).strip() for p in (src, dst)
    ]
    with open(work / f"{name}.log", "wb") as log:
        subprocess.run(
            [str(config.STARNET_DIR / "starnet++.exe"), *win, "256"],
            cwd=config.STARNET_DIR,
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    return tifffile.imread(dst)


def network(s, name, bands):
    """StarNet on the guarded residual of three bands, which it sees as one colour picture."""
    work = s.work
    pre = [np.load(work / f"{b}_pre.npy") for b in bands]
    enc = np.pad(
        np.stack([encode(a) for a in pre], 2), ((64, 64), (64, 64), (0, 0)), mode="reflect"
    )
    res = starnet(work, name, enc)[64:-64, 64:-64]
    for k, b in enumerate(bands):
        # Subtracting what the network removed keeps cores above the 16-bit range.
        y = pre[k] - np.maximum(0, decode(encode(pre[k])) - decode(res[:, :, k]))
        np.save(work / f"{b}_sl.npy", y.astype("f4"))
        print(
            b,
            "starless",
            np.round(np.percentile(y[::5, ::5], [0, 1, 50, 99, 99.9, 100]), 3),
            flush=True,
        )


def remove_ray(y, good, pix, p0, p1, half=0.9, reach=420):
    """Take out one straight ray whose star is too far off the mosaic for the PSF model.

    The profile across the ray is a running median along it, minus the level on both sides.
    """
    p0, p1 = np.float64(p0), np.float64(p1)
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    n = np.array([-d[1], d[0]])
    length = int(np.linalg.norm(p1 - p0))
    side = int(3 * half / pix)
    m = np.float64([[d[0], n[0], p0[0] - side * n[0]], [d[1], n[1], p0[1] - side * n[1]]])
    size = (length, 2 * side + 1)
    strip = cv.warpAffine(y, m, size, flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)
    ok = (
        cv.warpAffine(good.astype("f"), m, size, flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP) > 0.99
    )
    o = np.arange(-side, side + 1) * pix
    out = abs(o) > half
    prof = np.zeros_like(strip)
    knots = np.arange(0, length, reach // 4)
    cols = []
    for k in knots:
        z = slice(max(0, k - reach // 2), k + reach // 2)
        a = np.where(ok[:, z], strip[:, z], np.nan)
        if (
            np.isfinite(a).mean() < 0.4
            or min(np.isfinite(a[: side // 2]).mean(), np.isfinite(a[-side // 2 :]).mean()) < 0.1
        ):
            cols.append(np.zeros(len(o)))
            continue
        v = np.nanmedian(a, 1)
        base = out & np.isfinite(v)
        v = np.nan_to_num(v - np.polyval(np.polyfit(o[base], v[base], 1), o))
        cols.append(
            np.maximum(0, cv.GaussianBlur(v.astype("f")[:, None], (0, 0), 2).ravel())
            * taper((1.4 * half - abs(o)) / (0.4 * half))
        )
    cols = np.array(cols)
    if reach > 200:
        cols[-1] = 0  # the long ray fades out before the outflow
    for i in range(len(o)):
        prof[i] = np.interp(np.arange(length), knots, cols[:, i])
    back = cv.invertAffineTransform(m)
    return y - cv.warpAffine(
        prof, back, y.shape[::-1], flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
    ), prof.max()


def finish(s, dest):
    """Repair where the model was strong and write the starless bands.

    Holes inside the mosaic stay filled, the outside is NaN, and OBSERVED keeps the pixels
    that were really measured.
    """
    work = s.work
    level = 0
    for b in s.level:
        level = level + np.sqrt(np.maximum(0, np.load(work / f"{b}_model.npy"))) / 7
    a = blur(level.astype("f"), 6) ** 2
    weight = np.minimum((a / 0.165) ** 3, 2.5e7).astype("f")
    print("strong repair on", round(float(np.mean(weight > 1)), 4), flush=True)
    for b, (zero, unit) in s.level.items():
        _, good, head = read(s, b)
        q = np.arcsinh(np.load(work / f"{b}_sl.npy") / 0.42)
        z = smooth(q, weight)
        d = q - z
        y = 0.42 * np.sinh(z + 0.6 * d / (1 + (d / 0.046) ** 2))
        # Saturated cores and bad pixels keep their filled value; only the outside is empty.
        # FOOTPRINT follows DISPLAY for the later steps and OBSERVED keeps the original pixels.
        inside = binary_fill_holes(
            cv.morphologyEx(good.astype("u1"), cv.MORPH_CLOSE, np.ones((25, 25), "u1"))
        )
        out = np.where(inside, y * unit + zero, np.nan).astype("f4")
        out, peak = np.nan_to_num(out), 0
        for only, options in s.rays:
            if only is None or b in only:
                out, top = remove_ray(out, inside, s.pix, **options)
                peak = max(peak, top)
        out = np.where(inside, out, np.nan).astype("f4")
        print(b, "ray peak", round(float(peak), 4), flush=True)
        note = "Stars removed: STPSF fits with 60 arcsec wings, StarNet v2, residual repair."
        layers.write(dest / f"{b}.fits", out, head, inside, note, observed=good)
