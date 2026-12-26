"""Sharpen several bands to one common star profile, then reduce their noise.

One measured star profile per band gives a small zero-sum correction kernel toward the
same target, which keeps the ratio of the bands. The correction fades near gaps,
saturated stars and any mask from the caller. Denoising uses noise maps updated for it.

Remove saturated foreground stars first. GraXpert leaves dashes in their wings.
"""

import cv2
import numpy as np
from astropy.io import fits
from scipy.ndimage import map_coordinates

from Toolkit.color import smoothstep
from Toolkit.denoise import (
    MODEL,
    blocks,
    fill,
    fit,
    gauss,
    graxpert_even,
    noise_maps,
    normal,
    read_mosaic,
    smooth,
)

R = 20  # Half width of a stored PSF.
K = 16  # Half width of a correction kernel.
N = 256
# Common target in pixels: core FWHM, wing fraction, wing sigma.
CORE, WING, SPREAD = 3.2, 0.14, 4.0
CUTOFF, REG = 0.42, 0.0005
MARGIN = 32
KEEP = 0.85  # Grain kept, relative to the version without restoration.


def radii(r):
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    return np.hypot(y, x)


def radial(p, step=0.1):
    """Azimuthal mean profile by interpolation."""
    r = len(p) // 2
    t = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    q = np.arange(0, r - 0.5, step)
    at = [r + q[:, None] * np.sin(t), r + q[:, None] * np.cos(t)]
    return q, map_coordinates(p, at, order=3).mean(1)


def fwhm(p, pixel):
    """Width of a round profile, in arcsec for a pixel side in arcsec."""
    q, v = radial(p)
    v = v / v[0]
    i = int(np.argmax(v < 0.5))
    return pixel * 2 * (q[i - 1] + (q[i] - q[i - 1]) * (v[i - 1] - 0.5) / (v[i - 1] - v[i]))


def round_psf(p):
    q, v = radial(p)
    r = radii(len(p) // 2)
    k = np.interp(r, q, v) * smoothstep((len(p) // 2 - 1 - r) / 6)
    return (k / k.sum()).astype("f8")


def cutout(a, y, x, dy, dx, r=R):
    cut = a[y - r - 2 : y + r + 3, x - r - 2 : x + r + 3]
    move = np.float32([[1, 0, dx], [0, 1, dy]])
    flags = cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP
    p = cv2.warpAffine(cut, move, cut.shape[::-1], flags=flags, borderMode=cv2.BORDER_REFLECT)
    return p[2:-2, 2:-2]


def stars(a, weight, ok, limit=60):
    """Round compact peaks. Rows: y, x, dy, dx, FWHM px, peak, S/N, ellipticity."""
    maps, _ = noise_maps(a, weight)
    d = gauss(a, 1.2) - gauss(a, 5)
    sn = d / np.maximum(maps[1], 1e-5)
    top = (d == cv2.dilate(d, np.ones((15, 15), "u1"))) & (sn > limit) & (weight > 0.5)
    whole = cv2.erode(ok.astype("u1"), np.ones((2 * R + 5,) * 2, "u1"), borderValue=0) > 0
    yy, xx = np.mgrid[-7:8, -7:8]
    win = np.exp(-(yy**2 + xx**2) / 12.5)
    rows = []
    for y, x in zip(*np.nonzero(top & whole)):
        cut = a[y - 7 : y + 8, x - 7 : x + 8]
        q = fit(cut)
        if not q or not 2.4 < q[0] < 7:
            continue
        v = win * (cut - q[2])
        t = v.sum()
        cy, cx = (v * yy).sum() / t, (v * xx).sum() / t
        m = [
            (v * (yy - cy) ** 2).sum(),
            (v * (xx - cx) ** 2).sum(),
            (v * (yy - cy) * (xx - cx)).sum(),
        ]
        e = np.hypot(m[0] - m[1], 2 * m[2]) / (m[0] + m[1])
        rows.append((y, x, cy, cx, q[0], q[1], sn[y, x], e))
    return np.array(rows)


def measure_psf(images, weights, limits=(3.4, 5.0), reach=1.0):
    """Median round star per band from the same isolated stars in every band.

    Separate star lists would mix different cameras and leave a color error in cores.
    """
    lists, clean = [], []
    for a, w in zip(images, weights, strict=True):
        z, ok = fill(a)
        rows = stars(z, w, ok)
        broad = gauss(z, 40)
        y, x = rows[:, 0].astype(int), rows[:, 1].astype(int)
        keep = (rows[:, 4] > limits[0]) & (rows[:, 4] < limits[1]) & (rows[:, 7] < 0.25)
        keep &= broad[y, x] < np.percentile(broad, 65)
        lists.append(rows[keep])
        clean.append(z)
    same = lists[0]
    index = [np.arange(len(same))]
    for rows in lists[1:]:
        d = np.hypot(
            *(
                (same[:, None, k] + same[:, None, k + 2] - rows[:, k] - rows[:, k + 2])
                for k in (0, 1)
            )
        )
        index.append(np.where(d.min(1) < reach, d.argmin(1), -1))
    use = np.all([v >= 0 for v in index], axis=0)
    if use.sum() < 10:
        raise ValueError("Too few common stars for a PSF")
    outer, inner = radii(R) > 15, radii(R) < 4.5
    out = []
    for z, rows, v in zip(clean, lists, index):
        stack = []
        for row in rows[v[use]]:
            p = cutout(z, int(row[0]), int(row[1]), row[2], row[3])
            p = p - np.median(p[outer])
            stack.append(p / p[inner].sum())
        out.append(round_psf(np.median(stack, axis=0)))
    return out, int(use.sum())


def frequency(n=N):
    f = np.fft.fftfreq(n)
    return np.hypot(f[:, None], f[None])


def otf(k, n=N):
    r = len(k) // 2
    z = np.zeros((n, n))
    s = np.s_[n // 2 - r : n // 2 + r + 1]
    z[s, s] = k
    return np.fft.fft2(np.fft.ifftshift(z)).real


def image(h, r):
    n = len(h)
    s = np.s_[n // 2 - r : n // 2 + r + 1]
    return np.fft.fftshift(np.fft.ifft2(h).real)[s, s]


def design(psf, core=CORE, wing=WING, spread=SPREAD, cutoff=CUTOFF, reg=REG):
    """Zero-sum kernel that moves psf to the common target with bounded gain."""
    q = frequency()
    g = lambda s: np.exp(-2 * np.pi**2 * s**2 * q**2)
    goal = ((1 - wing) * g(core / 2.3548) + wing * g(spread)) * np.exp(-((q / cutoff) ** 8))
    h = otf(psf)
    reg = reg * (1 + 0.4 * (q / 0.2) ** 8)
    # Unsupported frequencies return to gain one or less instead of zero.
    rest = np.minimum(1, goal / np.maximum(h, 1e-4))
    gain = (goal * h + reg * rest) / (h * h + reg)
    k = image(gain - 1, K) * smoothstep((K - radii(K)) / 6)
    k[K, K] -= k.sum()
    if np.max(1 + otf(k)) > 4:
        raise ValueError("Gain above limit")
    return k


def restored_psf(psf, k):
    return image(otf(psf) * (1 + otf(k)), len(psf) // 2)


def saturated(a, peak=350.0, width=5.3, trail=0.04):
    """Mask of saturated stars with their bleed trails and near spikes.

    A clipped core fits much wider than the star profile. A galaxy nucleus is also
    wide, but its light at 12 pixels is still a large part of the peak.
    """
    out = np.zeros(a.shape, "u1")
    sharp = a - gauss(a, 25)
    top = (a == cv2.dilate(a, np.ones((41, 41), "u1"))) & (a > peak)
    ring = np.abs(radii(15) - 14) < 1
    for y, x in zip(*np.nonzero(top)):
        if min(y, x, a.shape[0] - 1 - y, a.shape[1] - 1 - x) < 15:
            continue
        q = fit(a[y - 7 : y + 8, x - 7 : x + 8])
        level = np.median(a[y - 15 : y + 16, x - 15 : x + 16][ring]) / a[y, x]
        if (q and q[0] < width) or level > 0.12:
            continue
        r = 150
        s = np.s_[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1]
        lab = cv2.connectedComponents((sharp[s] > trail * a[y, x]).astype("u1"))[1]
        hit = lab == lab[y - s[0].start, x - s[1].start]
        out[s] |= hit.astype("u1")
        cv2.circle(out, (int(x), int(y)), 14, 1, -1)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    return cv2.dilate(out, disc)


def strength(a, ok, weight, protect=None, ramp=12.0):
    """Correction strength from 0 to 1. protect is nonzero where nothing may change."""
    gap = cv2.copyMakeBorder((~ok).astype("u1"), 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    lab, stat = cv2.connectedComponentsWithStats(gap)[1:3]
    small = (stat[:, 4] < 80)[lab] & (gap > 0)
    # Single lost pixels are filled from their neighbors and need little distance.
    wide = cv2.distanceTransform(1 - (gap & ~small), cv2.DIST_L2, 5)
    near = cv2.distanceTransform(1 - small.astype("u1"), cv2.DIST_L2, 5)
    out = (smoothstep((wide - 4) / K) * smoothstep((near - 1) / 5))[1:-1, 1:-1]
    # The extreme rim of a chip holds dark specks that sharpening would deepen.
    rim = np.minimum(weight / (0.02 * float(np.median(weight[ok]))), 1).astype("f4")
    out = out * smoothstep(gauss(rim, 3))
    block = saturated(a)
    if protect is not None:
        block |= (np.nan_to_num(protect) > 0).astype("u1")
    if block.any():
        out = out * smoothstep(cv2.distanceTransform(1 - block, cv2.DIST_L2, 5) / ramp)
    return out.astype("f4")


def star_care(a, weight, ok, width, pixel):
    """Lower strength around stars where a small profile error would show as a ring.

    A star already narrower than the profile needs less sharpening. Around a very bright
    star even one percent stands out, and its core is white in the picture anyway.
    """
    out = np.ones(a.shape, "f4")
    r = 18
    soft = smoothstep((r - radii(r)) / 8)
    for y, x, _, _, w, peak, _, _ in stars(a, weight, ok, 100):
        y, x = int(y), int(x)
        cut = a[y - R : y + R + 1, x - R : x + R + 1]
        around = abs(float(np.median(cut[radii(R) > 10]))) + 3 / np.sqrt(weight[y, x])
        narrow = smoothstep((w * pixel / width - 0.84) / 0.13)
        bright = 1 - smoothstep(np.log(peak / around / 15) / np.log(4))
        # A close companion shares the factor, or its far side would keep a ring.
        near = np.s_[y - 12 : y + 13, x - 12 : x + 13]
        tops = (a[near] == cv2.dilate(a[near], np.ones((5, 5), "u1"))) & (a[near] > 0.2 * a[y, x])
        for dy, dx in np.argwhere(tops) - 12:
            v, u = max(r, y + dy), max(r, x + dx)
            s = np.s_[v - r : v + r + 1, u - r : u + r + 1]
            part = out[s]
            part[:] = np.minimum(
                part, (1 - (1 - narrow * bright) * soft)[: part.shape[0], : part.shape[1]]
            )
    return out


def common_strength(images, weights, protect=None, widths=None, pixel=None):
    """Smallest strength of all bands, so star colors keep one resolution."""
    out = None
    for i, (a, w) in enumerate(zip(images, weights, strict=True)):
        clean, ok = fill(a)
        s = strength(clean, ok, w, protect)
        if widths is not None:
            s = s * star_care(clean, w, ok, widths[i], pixel)
        out = s if out is None else np.minimum(out, s)
    return out


def restore(a, k, amount, noise=None):
    """Sharpen a signed image. NaN pixels stay NaN and constant light is unchanged.

    amount is the strength map. noise is the finest-plane noise map. With it, the
    result may not fall below the light around a bright compact source by more than grain.
    """
    clean, ok = fill(a)
    delta = cv2.filter2D(clean, cv2.CV_32F, k.astype("f4"), borderType=cv2.BORDER_REFLECT_101)
    out = clean + amount * delta
    if noise is not None:
        floor, near = ring_floor(clean, noise)
        out = out + near * np.maximum(0, floor - out)
    return np.where(ok, out, np.nan).astype("f4")


def ring_floor(clean, noise, size=11):
    """Lowest value a ring may reach, and where this applies, from 0 to 1.

    Dust lanes away from bright compact sources are free to get deeper.
    """
    soft = gauss(clean, 1.0)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    base = gauss(cv2.morphologyEx(soft, cv2.MORPH_OPEN, disc), 1.5)
    # Contrast of the brightest compact light within 9 pixels, in grain and in light.
    top = cv2.dilate(soft - base, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    pixel = noise / 0.31
    near = smoothstep((top / (6 * pixel + np.abs(base)) - 0.7) / 1.3)
    return np.minimum(base, clean) - pixel, near


def updated_maps(a, b, maps, n=24):
    """Scale the WHT noise maps by the scatter change that the restoration caused.

    Grain and small structure pass the same filter, so their local ratio follows the
    camera, the overlap and the protected areas without a detector map.
    """
    out = []
    for j, m in enumerate(maps):
        # Same planes as starlet(), one at a time to save memory.
        a1, b1 = smooth(a, 2**j), smooth(b, 2**j)
        p, q = (np.median(np.abs(blocks(v, n)), axis=2).astype("f4") for v in (a - a1, b - b1))
        a, b = a1, b1
        size = 2 + 2**j / 4
        ratio = gauss(q, size) / np.maximum(gauss(p, size), 1e-6)
        ratio = cv2.resize(ratio, m.shape[::-1], interpolation=cv2.INTER_LINEAR)
        out.append(m * np.clip(ratio, 0.8, 4))
    return out


def sources(b, maps):
    """Share from 0 to 1 of compact light that is clearly above the grain."""
    d = gauss(b, 1.3) - gauss(b, 5)
    scatter = 1.4826 * np.median(np.abs(blocks(d)), axis=2)
    unit = float(np.percentile(scatter / np.maximum(np.median(blocks(maps[1]), axis=2), 1e-6), 25))
    return smoothstep((d / np.maximum(unit * maps[1], 1e-6) - 3.8) / 1.7)


def natural(d, k, amount=1.0):
    """Undo the gain of kernel k, so kept grain looks like the grain of the input.

    amount is the strength map. Places that were never sharpened have no gain to undo,
    and removing it there would leave smooth patches.
    """
    h = image(1 / np.maximum(1 + otf(k), 1) - 1, K) * smoothstep((K - radii(K)) / 6)
    h[K, K] -= h.sum()
    return d + amount * cv2.filter2D(
        d, cv2.CV_32F, h.astype("f4"), borderType=cv2.BORDER_REFLECT_101
    )


def denoise(a, b, weight, k, work, name, graxpert, maps=None, keep=KEEP, amount=1.0):
    """Denoise b, the restored version of a. Both must be free of NaN.

    The amount of grain kept follows the noise of a, as in the earlier recipe. That
    grain loses the restoration gain, which would turn it into worms, while clear
    compact sources keep their restored light. Returns the image and the grain level.
    """
    if maps is None:
        maps, _ = noise_maps(a, weight)
    level = float(np.median(maps[0][normal(weight)]))
    new = updated_maps(a, b, maps)
    # The network leaves offsets in the outermost pixels, so they get a margin.
    pad = lambda v: np.pad(v, MARGIN, mode="reflect")
    clean = graxpert_even(pad(b), [pad(m) for m in new], work, name, graxpert)
    clean = clean[MARGIN:-MARGIN, MARGIN:-MARGIN]
    found = sources(b, new)
    share = np.minimum(1, keep * level / np.maximum(gauss(maps[0], 2), 1e-5))
    d = b - clean
    return clean + (1 - found) * share * natural(d, k, amount) + found * d, level


def save(path, out, a, weight, amount, head, cards):
    for key in ("CHECKSUM", "DATASUM"):
        head.remove(key, ignore_missing=True)
    for key, value, text in cards:
        head[key] = (value, text)
    head["HISTORY"] = "Regularized restoration to a common target before denoising."
    head["HISTORY"] = f"GraXpert {MODEL} after noise normalization, blended by noise."
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.ImageHDU(out, head, name="SCI"),
            fits.ImageHDU((a - out).astype("f4"), name="REMOVED"),
            fits.ImageHDU(weight, name="WHT"),
            fits.ImageHDU(amount, name="STRENGTH"),
        ]
    ).writeto(path, checksum=True, overwrite=True)


def measure(paths, dest, pixel):
    """Write one star profile per band. paths: {band: mosaic}."""
    dest.mkdir(parents=True, exist_ok=True)
    data = [read_mosaic(path) for path in paths.values()]
    psfs, n = measure_psf([d[0] for d in data], [d[1] for d in data])
    for band, psf in zip(paths, psfs):
        head = fits.Header(
            {"FILTER": band, "PIXSCALE": pixel, "NSTAR": n, "FWHM": fwhm(psf, pixel)}
        )
        path = dest / f"{band}_psf.fits"
        fits.writeto(path, psf.astype("f4"), head, checksum=True, overwrite=True)
        print(band, n, "stars, FWHM", round(fwhm(psf, pixel), 4), flush=True)


def run(paths, psfs, work, dest, graxpert, pixel, protect=None, bands=None):
    """Restore and denoise. All bands set the strength, `bands` limits what is written.

    psfs: {band: file written by `measure`}. protect: nonzero where nothing may be sharpened. `work` caches the network output by
    band name, so give changed input a new folder.
    """
    work.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    data = {b: read_mosaic(path) for b, path in paths.items()}
    shapes = {b: fits.getdata(path).astype("f8") for b, path in psfs.items()}
    images, weights = zip(*(d[:2] for d in data.values()))
    amount = common_strength(
        images, weights, protect, [fwhm(q, pixel) for q in shapes.values()], pixel
    )
    del images, weights
    for band, psf in shapes.items():
        a, w, head = data.pop(band)
        if bands and band not in bands:
            continue
        clean, ok = fill(a)
        maps, _ = noise_maps(clean, w)
        k = design(psf)
        b, _ = fill(restore(a, k, amount, maps[0]))
        out, level = denoise(clean, b, w, k, work, band, graxpert, maps, amount=amount)
        out = np.where(ok, out, np.nan).astype("f4")
        before, after = fwhm(psf, pixel), fwhm(restored_psf(psf, k), pixel)
        cards = [
            ("METHOD", "deconv_graxpert_blend", ""),
            ("GRAINLEV", KEEP * level, "Finest-plane grain kept"),
            ("PSFIN", before, "Measured input star FWHM, arcsec"),
            ("PSFOUT", after, "Expected restored FWHM, arcsec"),
        ]
        save(dest / f"{band}.fits", out, a, w, amount, head, cards)
        print(band, "FWHM", round(before, 4), "to", round(after, 4), flush=True)
