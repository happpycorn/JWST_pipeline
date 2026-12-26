"""Fixed-template layers of a galaxy: young, disk and old starlight, dust, warm excess.

Fix the spectral anchors, keep the rest as signed excess, and trust only layers that
survive the checks. The optical bands give the starlight. Two anchors leave smooth
structure in a bulge, so there are three. The infrared bands, after removing predicted
starlight, give dust with one typical color plus a signed excess of the last band.
Names describe colors, not calibrated species.

Toolkit.unmix fits all bands of a nebula together. This one keeps optical and infrared
apart, because dust emission and starlight share no template.
"""

import json
from dataclasses import dataclass

import cv2
import numpy as np
from astropy.io import fits

from Toolkit.deconvolve import match
from Toolkit.starcheck import read, stars

RIDGE = 0.03  # Optical damping for the similar anchors.
LAYERS = ("YOUNG", "DISK", "OLD", "DUST", "EXCESS15")


@dataclass(frozen=True)
class Setup:
    optical: dict  # band: (factor to MJy/sr, scale that balances the bands), blue to red
    infrared: dict  # band: F_nu of an old population relative to the last optical band
    pixel: float  # arcsec
    fwhm: float  # common resolution in arcsec
    residuals: dict  # layer name: optical band whose residual is saved
    ignore: tuple = ()  # x0, x1, y0, y1 kept out of the templates, in layer pixels

    @property
    def bands(self):
        return (*self.optical, *self.infrared)

    @property
    def scale(self):
        return np.array([v[1] for v in self.optical.values()])


def nnls(x, b):
    """Exact small NNLS via active sets, including the all-zero solution."""
    n, k = len(x), len(b)
    ans = np.zeros((n, k))
    best = np.zeros(n)
    for mask in range(1, 1 << k):
        inds = np.flatnonzero(mask & (1 << np.arange(k)))
        a = b[inds]
        c = x @ np.linalg.pinv(a)
        gain = np.sum(c * (x @ a.T), axis=1)
        use = (c.min(1) >= 0) & (gain > best)
        ans[use] = 0
        ans[np.ix_(use, inds)] = c[use]
        best[use] = gain[use]
    return ans


def matched(a, sigma):
    """Normalized blur, then 2 x 2 bins. Tiny gaps close, open areas stay NaN."""
    ok = np.isfinite(a)
    mass = cv2.GaussianBlur(ok.astype("f4"), (0, 0), sigma)
    top = cv2.GaussianBlur(np.where(ok, a, 0).astype("f4"), (0, 0), sigma)
    near = cv2.morphologyEx(ok.astype("uint8"), cv2.MORPH_CLOSE, np.ones((25, 25), "uint8"))
    return shrink(np.where((mass > 0.3) & (near > 0), top / np.maximum(mass, 0.01), np.nan))


def shrink(a):
    h, w = a.shape
    return a.reshape(h // 2, 2, w // 2, 2).mean((1, 3)).astype("f4")


def cube(s, paths, cat, starless, psfs):
    """All bands at one resolution, on 2 x 2 bins.

    Star widths come from `paths`, the bands with stars. Pixels come from
    `starless`, a function that returns the plane of a band without its stars.
    psfs: unit-sum kernels of the infrared bands, whose cores are not Gaussian.
    """
    planes, info = [], {}

    def width(a, wcs):
        found = stars(a, wcs, cat, wcs).values()
        return float(np.median([v[2] for v in found])), len(found)

    for b in s.bands:
        a, ref, _ = read(paths[b])
        first, _ = width(a, ref)
        small = ref.slice((slice(0, None, 2), slice(0, None, 2)))
        small.wcs.crpix = (ref.wcs.crpix - 0.5) / 2 + 0.5
        free = starless(b)
        if b in s.optical:
            factor, goal = s.optical[b][0], s.fwhm
            for _ in range(2):  # One correction for non-Gaussian cores.
                sigma = np.sqrt(max(goal**2 - first**2, 0.05**2)) / 2.355 / s.pixel
                final, n = width(matched(a, sigma), small)
                goal = np.sqrt(max(goal**2 + s.fwhm**2 - final**2, first**2 + 1e-4))
            z = matched(free, sigma)
        else:
            factor = 1.0
            final, n = width(shrink(match(a, psfs[b], s.fwhm, pixel=s.pixel)), small)
            z = shrink(match(free, psfs[b], s.fwhm, pixel=s.pixel))
        info[b] = {"factor": factor, "fwhm_in": first, "fwhm": final, "n": n}
        planes.append(z * factor)
        print(b, json.dumps(info[b]), flush=True)
    return np.stack(planes), small, info


def optical(x, anchors, scale):
    """Two nonnegative anchors. Falls back on the redder bands without blue data."""
    out = np.full((2, *x.shape[1:]), np.nan, "f4")
    for use in (slice(0, len(scale)), slice(2, len(scale))):
        ok = np.isfinite(x[use]).all(0) & ~np.isfinite(out[0])
        a = (anchors / scale)[:, use].T
        y = x[use][:, ok] / scale[use, None]
        c = np.linalg.pinv(a) @ y
        for i in (0, 1):  # Exact two-variable active set.
            j = 1 - i
            only = np.maximum(a[:, j] @ y / (a[:, j] @ a[:, j]), 0)
            bad = c[i] < 0
            c[:, bad] = 0
            c[j, bad] = only[bad]
        out[:, ok] = c
    return out


def optical3(x, anchors, scale):
    """Young, disk and old light. Without blue data only the first two are used."""
    out = np.zeros((3, *x.shape[1:]), "f4")
    out[:2] = optical(x, anchors[:2], scale)
    out[2][np.isnan(out[0])] = np.nan
    n = len(scale)
    ok = np.isfinite(x[:n]).all(0)
    a = anchors / scale
    damp = np.diag(np.linalg.norm(a, axis=1)) * np.sqrt(RIDGE)
    a = np.hstack([a, damp])
    y = np.pad((x[:n, ok] / scale[:, None]).T, ((0, 0), (0, 3)))
    parts = [nnls(y[i : i + 200000], a) for i in range(0, len(y), 200000)]
    out[:, ok] = np.concatenate(parts).T
    return out


def ends(x, train):
    """Median optical spectra of bright training pixels: bluest, middle, reddest."""
    a = x[:, train].T
    total = a.sum(1)
    a = a[(a.min(1) > 0) & (total > np.percentile(total, 60))]
    r = a[:, 1] / a[:, -1]
    lo, m0, m1, hi = np.percentile(r, [2, 45, 55, 98])
    picks = (r >= hi, (r > m0) & (r < m1), r <= lo)
    rows = [np.median(a[u] / a[u].sum(1, keepdims=True), 0) for u in picks]
    return np.array([v / v.sum() for v in rows])


def dust(x, share, old_light, train, color=None):
    """Typical dust from the first two of three infrared bands, then the signed remainder.

    share: starlight of each band relative to old_light, the last optical band.
    """
    clean = np.stack([z - k * old_light for z, k in zip(x, share, strict=True)])
    if color is None:
        s = clean[:, train]
        use = (s[0] > np.percentile(s[0], 70)) & (s.min(0) > 0)
        color = np.median(s[1:, use] / s[0, use], axis=1)
    w = np.array([1.0, 1 / color[0]])  # Equal say for the two PAH-rich bands.
    main = (w[0] * clean[0] + w[1] * clean[1]) / 2
    return main, clean[2] - color[1] * main, clean[1] / color[0] - clean[0], color


def fit(s, x, info):
    """Layers from the matched cube, with checks on held-out blocks added to info."""
    n, share = len(s.optical), list(s.infrared.values())
    optic, warm = x[:n], x[n:]
    full = np.isfinite(x).all(0)
    y, u = np.indices(full.shape)
    fair = full
    if s.ignore:
        x0, x1, y0, y1 = s.ignore
        fair = full & ~((u >= x0) & (u < x1) & (y >= y0) & (y < y1))
    block = (u // 120 + 2 * (y // 120)) % 5
    train = fair & (block != 0)
    anchors = ends(optic, train)
    young, disk, old = light = optical3(optic, anchors, s.scale)
    model = np.tensordot(anchors.T, light, 1)
    red = model[-1]
    main, excess, balance, color = dust(warm, share, red, train)
    test = fair & (block == 0) & (optic[-1] > np.percentile(optic[-1][fair], 40))
    err = optic - model
    info["anchors"] = anchors.tolist()
    info["dust_color"] = color.tolist()
    info["test_error"] = [
        float(np.sqrt(np.mean(e[test] ** 2) / np.mean(z[test] ** 2))) for e, z in zip(err, optic)
    ]
    stable, thin = [], np.s_[::3, ::3]
    for k in range(1, 5):
        part = train & (block != k)
        q = optical3(optic[:, ::3, ::3], ends(optic, part), s.scale)
        m, e, *_ = dust(warm[:, ::3, ::3], share, red[thin], part[thin])
        pick = test[thin]
        pairs = zip((young, disk, old, main, excess), (*q, m, e))
        stable.append([float(np.corrcoef(i[thin][pick], j[pick])[0, 1]) for i, j in pairs])
    info["stability_min_r"] = np.min(stable, 0).tolist()
    info["dust_correlation"] = float(np.corrcoef(main[test], excess[test])[0, 1])
    part = (share[0] * red / warm[0])[test & (warm[0] > 0.5)]
    info["star_share_infrared"] = [float(v) for v in np.percentile(part, [10, 50, 90, 99])]
    layers = dict(zip(LAYERS, (young, disk, old, main, excess))) | {"PAHBAL": balance}
    bands = list(s.optical)
    return layers | {name: err[bands.index(b)] for name, b in s.residuals.items()}


def run(s, paths, cat, starless, psfs, dest):
    """Match the bands, fit the layers, and write components.fits and components.json."""
    dest.mkdir(parents=True, exist_ok=True)
    x, wcs, info = cube(s, paths, cat, starless, psfs)
    layers = fit(s, x, info)
    hdus = [fits.PrimaryHDU()]
    for name, z in layers.items():
        head = wcs.to_header()
        head["BUNIT"] = "MJy/sr"
        hdus.append(fits.ImageHDU(z.astype("f4"), head, name=name))
    for b, z in zip(s.bands, x, strict=True):
        hdus.append(fits.ImageHDU(z, wcs.to_header(), name=b))
    fits.HDUList(hdus).writeto(dest / "components.fits", checksum=True, overwrite=True)
    (dest / "components.json").write_text(json.dumps(info, indent=2))
    print(json.dumps({k: v for k, v in info.items() if k not in s.bands}, indent=1), flush=True)


def lights(path, mean, share, excess=0.16):
    """Four display lights from components.fits: young, disk, old, dust.

    mean: typical strength of each layer. share: brightness of each light at that
    strength. excess: how much of the warm excess counts as dust.
    """
    with fits.open(path) as h:
        z = {k: np.maximum(np.nan_to_num(h[k].data), 0) / m for k, m in zip(LAYERS, mean)}
    dust = z["DUST"] + excess * z["EXCESS15"]
    rows = [z["YOUNG"], z["DISK"], z["OLD"], dust]
    return np.stack([s * r for s, r in zip(share, rows)]).astype("f4")


def levels(w, share):
    """Sky and reference light, fixed on the smooth layers so detail cannot move them."""
    y = w.sum(0)
    seen = w[0] / share[0] + w[1] / share[1] + w[2] / share[2] > 1.5
    return 0.8 * np.percentile(y, 3), np.median(y[seen])
