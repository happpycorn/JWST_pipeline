"""Match the STPSF core width to real L483 stars, as in N159 trial 53 (calibrate.py).

    python -m scripts.l483_kernel GRID_DIR PSF_DIR CATALOG.npz OUTPUT.fits

Writes a cube of 37x37 kernels labelled BANDn, ready for `python -m Toolkit restore`.
One star in five is held out and only used to check the fitted width.
"""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from astropy.io import fits
from scipy.ndimage import map_coordinates

BANDS = ("F115W", "F187N", "F200W", "F335M", "F444W", "F470N")
PIX = 0.0307


def radial(folder, band):
    ps, h = fits.getdata(folder / f"{band}_psf.fits", header=True)
    px = h["PIXELSCL"]
    # Detector pixel plus the interpolation onto the grid.
    ps = cv.GaussianBlur(ps.astype("f"), (0, 0), 2 * np.sqrt(0.48**2 + 1 / 12))
    bins = np.arange(0, 54.01, 0.025)
    p = np.linspace(0, 2 * np.pi, 256, endpoint=False)
    at = np.stack([np.sin(p), np.cos(p)])[:, None] * bins[None, :, None] * PIX / px + (len(ps) - 1) / 2
    v = map_coordinates(ps, at, order=3).mean(1)
    return v / v[0]


def kernel(profile, scale):
    y, x = np.mgrid[-18:19, -18:19]
    r = np.hypot(y, x)
    t = np.clip((17 - r) / 6, 0, 1)
    k = np.interp(r * 40 / scale, np.arange(len(profile)), profile) * t * t * (3 - 2 * t)
    return k / k.sum()


def width(k):
    r = k.shape[0] // 2
    v = k[r, r:] / k[r, r]
    return 2 * np.interp(0.5, v[:9][::-1], np.arange(9)[::-1])


def cutouts(im, good, xy, w, rad=24):
    y, x = np.mgrid[-rad : rad + 1, -rad : rad + 1].astype("f")
    for n, (u, v) in enumerate(xy):
        i, j = round(float(u)), round(float(v))
        if min(i, j, im.shape[1] - 1 - i, im.shape[0] - 1 - j) < rad + 2:
            continue
        rect = np.s_[j - rad : j + rad + 1, i - rad : i + rad + 1]
        if not good[rect].all():
            continue
        a, r = im[rect].copy(), np.hypot(x, y)
        outer = a[(r > 2.5 * w) & (r < 3.8 * w)]
        sky = np.median(outer)
        scatter = 1.4826 * np.median(abs(outer - sky))
        a -= sky
        peak = a[r < w].max()
        if peak < 25 * scatter or a[r < 3 * w].max() > peak * 1.02:
            continue
        cx, cy = u - i, v - j
        for _ in range(5):
            h = np.maximum(0, a) * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (0.70 * w * w))
            cx, cy = (h * x).sum() / h.sum(), (h * y).sum() / h.sum()
        if np.hypot(cx - u + i, cy - v + j) > 0.6 * w:
            continue
        r = np.hypot(x - cx, y - cy)
        m = r < 1.3 * w
        yield n, r[m], a[m] / peak


def main(grid, folder, catalog, dest):
    cat = np.load(catalog)
    xy = cat["pos"]
    head, cube = fits.Header({"PIXSCALE": PIX}), []
    print("band  stars held_out  model_FWHM scale FWHM  held-out width error before/after")
    for n, band in enumerate(BANDS):
        with fits.open(grid / f"{band}.fits") as h:
            im = h[1].data.astype("f4")
        good = np.isfinite(im)
        profile = radial(folder, band)
        start, scales = width(kernel(profile, 1)), np.arange(0.65, 1.455, 0.005)
        rows = []
        for i, r, v in cutouts(np.nan_to_num(im), good, xy, start):
            m = np.interp(r[None] * 40 / scales[:, None], np.arange(len(profile)), profile)
            amp = (m * v).sum(1) / (m * m).sum(1)
            e = np.sqrt(((m * amp[:, None] - v) ** 2).sum(1) / (v * v).sum())
            k = e.argmin()
            if 0 < k < len(scales) - 1 and e[k] < 0.21:
                rows.append((i, scales[k], e[k]))
        a = np.array(rows)
        hold = np.arange(len(a)) % 5 == 0
        assert hold.sum() >= 8 and (~hold).sum() >= 30, (band, len(a))
        s = np.median(a[~hold, 1])
        cube.append(kernel(profile, s))
        head[f"BAND{n + 1}"] = band
        print(band, len(a), hold.sum(), *np.round([start, s, width(cube[-1]), np.median(abs(a[hold, 1] - 1)),
              np.median(abs(a[hold, 1] - s))], 4), flush=True)
    fits.writeto(dest, np.array(cube, "f4"), head, overwrite=True)


if __name__ == "__main__":
    main(*(Path(p) for p in sys.argv[1:5]))
