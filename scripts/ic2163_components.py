"""Fixed-template components of IC 2163 + NGC 2207 on the wallpaper frame.

Follows the N159 lesson: fix the spectral anchors, keep the rest as signed excess,
and only trust layers that survive the checks. HST gives young, disk and old light.
Two optical anchors left smooth structure in the NGC 2207 bulge, so there are three.
The reddest one peaks smoothly in both nuclei: old stars, not mainly dust reddening.
MIRI,
after removing predicted starlight, gives dust with one typical color plus a signed
F1500W excess. Names describe colors, not calibrated species.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

from scripts.ic2163_deconv_miri import match
from scripts.ic2163_grid import BANDS, catalog, read, stars
from scripts.ic2163_unmix import nnls

FWHM = 0.60
PIXEL = 0.05
SCALE = np.array([0.087, 0.210, 0.312, 0.498])  # Balances the four HST bands.
RIDGE = 0.03  # Same optical damping as the v1 fit, for the similar anchors.
# F_nu of an old population relative to F814W. Giants: I - [3.6] about 2.0 (Vega),
# then the usual stellar 8, 11 and 15 micron fractions of 3.6 micron light.
STARLIGHT = {"F770W": 0.18, "F1130W": 0.09, "F1500W": 0.055}


def paths(wide, blue="HST_blue_v2"):
    gx = wide / "HST_v12_graxpert"
    blue = wide / blue
    miri = wide / "MIRI_v5_mended"
    folders = (blue, blue, gx, gx, miri, miri, miri)
    return {b: d / f"{b}.fits" for b, d in zip(BANDS, folders, strict=True)}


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


def cube(wide, root, blue, bands=None, psfs=None):
    """Seven bands at one resolution. `bands` replaces the pixels, for example with
    starless layers. Star widths still come from the original bands. `psfs` gives MIRI
    a measured kernel instead of a Gaussian blur."""
    old = json.loads((root / "06_unmix_v1/grid.json").read_text())
    cat = catalog(root)
    planes, info = [], {}
    for b, path in paths(wide, blue).items():
        a, ref, _ = read(path)
        if b in STARLIGHT:
            factor = 1.0
        else:
            factor = old[b]["conversion"]
        width = float(np.median([s[2] for s in stars(a, ref, cat, ref).values()]))
        goal = FWHM
        kernel = None
        if psfs is not None and b in STARLIGHT:
            kernel = fits.getdata(psfs / f"{b}_psf.fits").astype("f4")
        small = ref.slice((slice(0, None, 2), slice(0, None, 2)))
        small.wcs.crpix = (ref.wcs.crpix - 0.5) / 2 + 0.5
        for _ in range(2):  # One correction for non-Gaussian cores.
            sigma = np.sqrt(max(goal**2 - width**2, 0.05**2)) / 2.355 / PIXEL
            z = shrink(match(a, kernel, FWHM)) if kernel is not None else matched(a, sigma)
            last = sigma
            seen = stars(z, small, cat, small)
            final = float(np.median([s[2] for s in seen.values()]))
            goal = np.sqrt(max(goal**2 + FWHM**2 - final**2, width**2 + 1e-4))
        info[b] = {"factor": factor, "fwhm_in": width, "fwhm": final, "n": len(seen)}
        if bands is not None:
            a = read(bands / f"{b}.fits")[0]
            z = shrink(match(a, kernel, FWHM)) if kernel is not None else matched(a, last)
        planes.append(z * factor)
        print(b, json.dumps(info[b]), flush=True)
    return np.stack(planes), small, info


def optical(x, anchors):
    """Two nonnegative anchors. Falls back on F555W and F814W without blue data."""
    out = np.full((2, *x.shape[1:]), np.nan, "f4")
    for use in (slice(0, 4), slice(2, 4)):
        ok = np.isfinite(x[use]).all(0) & ~np.isfinite(out[0])
        a = (anchors / SCALE)[:, use].T
        y = x[use][:, ok] / SCALE[use, None]
        c = np.linalg.pinv(a) @ y
        for i in (0, 1):  # Exact two-variable active set.
            j = 1 - i
            only = np.maximum(a[:, j] @ y / (a[:, j] @ a[:, j]), 0)
            bad = c[i] < 0
            c[:, bad] = 0
            c[j, bad] = only[bad]
        out[:, ok] = c
    return out


def optical3(x, anchors):
    """Young, disk and old light. Without blue data only the first two are used."""
    out = np.zeros((3, *x.shape[1:]), "f4")
    out[:2] = optical(x, anchors[:2])
    out[2][np.isnan(out[0])] = np.nan
    ok = np.isfinite(x[:4]).all(0)
    a = anchors / SCALE
    damp = np.diag(np.linalg.norm(a, axis=1)) * np.sqrt(RIDGE)
    a = np.hstack([a, damp])
    y = np.pad((x[:4, ok] / SCALE[:, None]).T, ((0, 0), (0, 3)))
    parts = [nnls(y[i : i + 200000], a) for i in range(0, len(y), 200000)]
    out[:, ok] = np.concatenate(parts).T
    return out


def ends(x, train):
    """Median optical spectra of bright training pixels: bluest, middle, reddest."""
    a = x[:4, train].T
    total = a.sum(1)
    a = a[(a.min(1) > 0) & (total > np.percentile(total, 60))]
    r = a[:, 1] / a[:, 3]
    lo, m0, m1, hi = np.percentile(r, [2, 45, 55, 98])
    picks = (r >= hi, (r > m0) & (r < m1), r <= lo)
    rows = [np.median(a[u] / a[u].sum(1, keepdims=True), 0) for u in picks]
    return np.array([v / v.sum() for v in rows])


def dust(x, old_light, train, color=None):
    """Typical dust from F770W and F1130W, then the signed F1500W remainder."""
    clean = np.stack(
        [x[4 + i] - STARLIGHT[b] * old_light for i, b in enumerate(BANDS[4:])]
    )
    if color is None:
        s = clean[:, train]
        use = (s[0] > np.percentile(s[0], 70)) & (s.min(0) > 0)
        color = np.median(s[1:, use] / s[0, use], axis=1)
    w = np.array([1.0, 1 / color[0]])  # Equal say for the two PAH-rich bands.
    main = (w[0] * clean[0] + w[1] * clean[1]) / 2
    return main, clean[2] - color[1] * main, clean[1] / color[0] - clean[0], color


def main(root, wide, dest, blue="HST_blue_v2", bands=None, psfs=None):
    cv2.setNumThreads(3)
    dest.mkdir(parents=True, exist_ok=False)
    x, wcs, info = cube(wide, root, blue, bands, psfs)
    full = np.isfinite(x).all(0)
    y, u = np.indices(full.shape)
    # Leave the foreground star group and frame edges out of the templates.
    fair = full & ~((u < 260) & (y > 170) & (y < 420))
    block = (u // 120 + 2 * (y // 120)) % 5
    train = fair & (block != 0)
    anchors = ends(x, train)
    young, disk, old = light = optical3(x, anchors)
    model = np.tensordot(anchors.T, light, 1)
    share = model[3]
    main_dust, excess, balance, color = dust(x, share, train)
    test = fair & (block == 0) & (x[3] > np.percentile(x[3, fair], 40))
    err = x[:4] - model
    info["anchors"] = anchors.tolist()
    info["dust_color"] = color.tolist()
    info["test_error"] = [
        float(np.sqrt(np.mean(err[i, test] ** 2) / np.mean(x[i, test] ** 2)))
        for i in range(4)
    ]
    stable = []
    for k in range(1, 5):
        part = train & (block != k)
        a = ends(x, part)
        q = optical3(x[:, ::3, ::3], a)
        m, e, *_ = dust(x[:, ::3, ::3], share[::3, ::3], part[::3, ::3])
        pick = test[::3, ::3]
        pairs = zip((young, disk, old, main_dust, excess), (*q, m, e))
        stable.append(
            [float(np.corrcoef(i[::3, ::3][pick], j[pick])[0, 1]) for i, j in pairs]
        )
    info["stability_min_r"] = np.min(stable, 0).tolist()
    info["dust_correlation"] = float(np.corrcoef(main_dust[test], excess[test])[0, 1])
    info["star_share_f770w"] = [
        float(v)
        for v in np.percentile(
            (STARLIGHT["F770W"] * share / x[4])[test & (x[4] > 0.5)], [10, 50, 90, 99]
        )
    ]
    layers = {
        "YOUNG": young,
        "DISK": disk,
        "OLD": old,
        "DUST": main_dust,
        "EXCESS15": excess,
        "PAHBAL": balance,
        "RES555": err[2],
        "RES336": err[0],
    }
    hdus = [fits.PrimaryHDU()]
    for name, z in layers.items():
        head = wcs.to_header()
        head["BUNIT"] = "MJy/sr"
        hdus.append(fits.ImageHDU(z.astype("f4"), head, name=name))
    for b, z in zip(BANDS, x, strict=True):
        hdus.append(fits.ImageHDU(z, wcs.to_header(), name=b))
    fits.HDUList(hdus).writeto(dest / "components.fits", checksum=True)
    (dest / "components.json").write_text(json.dumps(info, indent=2))
    print(json.dumps({k: v for k, v in info.items() if k not in BANDS}, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("wide", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--blue", default="HST_blue_v2", help="folder with F336W and F439W")
    p.add_argument("--bands", type=Path, help="folder with replacement pixels, e.g. starless")
    p.add_argument("--psfs", type=Path, help="folder with MIRI PSFs for the matching")
    main(**vars(p.parse_args()))
