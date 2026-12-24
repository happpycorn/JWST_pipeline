"""Prepare a signed, low-resolution analysis grid for the IC 2163 seven-band trial."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

BANDS = ("F336W", "F439W", "F555W", "F814W", "F770W", "F1130W", "F1500W")


# Reprocessed PC1 layers that replace the V9 mosaics in the color fit.
REPAIRED = {
    "F336W": "V10_F336W/F336W_main.fits",
    "F439W": "V11_F439W/F439W_blue.fits",
}


def listed(path):
    """Read a SHA256SUMS file. Names may carry a leading ./"""
    rows = (line.split(maxsplit=1) for line in path.read_text().splitlines())
    return {name.removeprefix("./"): digest for digest, name in rows}


def inputs(root):
    return [
        root / "HST/V9_IC2163/recommended205" / (b + ".fits") for b in BANDS[:4]
    ] + [
        root / f"00_MAST/JWST_6553_I2D/jw06553-o001_t001_miri_{b.lower()}_i2d.fits"
        for b in BANDS[4:]
    ]


def scale(w):
    return 3600 * np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix)))


def read(path):
    with fits.open(path) as h:
        if h[0].header.get("BGTYPE") in ("PLANE", "DETPAT"):
            a = h[0].data.astype("f4")
            np.testing.assert_equal(np.isfinite(a), h["FOOTPRINT"].data)
            return a, WCS(h[0].header), h[0].header["BUNIT"]
        if "DISPLAY" in h:
            a = h["DISPLAY"].data.astype("f4")
            return a, WCS(h["DISPLAY"].header), h["DISPLAY"].header["BUNIT"]
        a = h["SCI"].data.astype("f4")
        ok = (h["WHT"].data > 0) & np.isfinite(a)
        if "FOOTPRINT" in h:
            ok &= h["FOOTPRINT"].data > 0
        a[~ok] = np.nan
        return a, WCS(h["SCI"].header), h["SCI"].header["BUNIT"]


def stars(a, w, t, ref):
    """Fit compact Gaia counterparts, report positions on the original HST grid."""
    out = {}
    sc = scale(w)
    rad = round(1.2 / sc)
    yy, xx = np.mgrid[-rad : rad + 1, -rad : rad + 1]
    x, y = w.world_to_pixel_values(t["ra"], t["dec"])
    for i, (u, v) in enumerate(zip(x, y)):
        if min(u, v, a.shape[1] - u, a.shape[0] - v) < rad + 2:
            continue
        ix, iy = round(u), round(v)
        stamp = a[iy + yy, ix + xx].astype(float)
        if not np.isfinite(stamp).all():
            continue
        stamp -= np.median(stamp)
        if stamp.max() <= 0:
            continue
        stamp /= stamp.max()
        cy, cx = np.unravel_index(np.argmax(stamp), stamp.shape)
        if np.hypot(cx - rad, cy - rad) * sc > 0.75:
            continue

        def fun(p, stamp=stamp):
            f, dx, dy, s, b = p
            return (
                f * np.exp(-0.5 * ((xx - dx) ** 2 + (yy - dy) ** 2) / s**2) + b - stamp
            ).ravel()

        fit = least_squares(
            fun, [1, cx - rad, cy - rad, 1.7, 0], method="lm", max_nfev=55
        )
        f, dx, dy, s, _ = fit.x
        width = abs(s) * 2.355 * sc
        if (
            f < 0.6
            or np.std(fit.fun) > 0.081
            or not 0.12 < width < 0.88
            or np.hypot(ix + dx - u, iy + dy - v) * sc > 0.7
        ):
            continue
        rx, ry = ref.world_to_pixel_values(*w.pixel_to_world_values(ix + dx, iy + dy))
        out[i] = [float(rx), float(ry), float(width)]
    return out


def catalog(root):
    t = Table.read(root / "HST/V6_IC2163/survey/gaia_wide.csv", format="ascii.csv")
    return t[np.argsort(t["phot_g_mean_mag"])]


def audit(paths, cat, ref):
    records = {}
    for b, p in zip(BANDS, paths, strict=True):
        a, w, _ = read(p)
        s = stars(a, w, cat, ref)
        records[b] = s
        y, x = np.indices(a[::8, ::8].shape)
        ra, dec = w.pixel_to_world_values(x * 8, y * 8)
        u, v = ref.world_to_pixel_values(ra, dec)
        r = np.hypot((u - 2519.5) * 0.05, (v - 1109.5) * 0.05)
        d = a[::8, ::8]
        print(
            b,
            len(s),
            np.round(np.percentile(np.array(list(s.values()))[:, 2], [16, 50, 84]), 3),
            np.round(
                np.nanpercentile(d[r > 140] if b in BANDS[4:] else d, [10, 30, 50, 99]),
                3,
            ),
            np.round(np.nanpercentile(d[r < 90], [1, 20, 50, 99]), 3),
            flush=True,
        )
    for b in BANDS:
        for base in ["F555W", "F770W"] if b in BANDS[4:] else ["F555W"]:
            ix = sorted(set(records[b]) & set(records[base]))
            d = (
                np.array([np.subtract(records[b][i], records[base][i])[:2] for i in ix])
                * 0.05
            )
            print(
                b,
                base,
                len(ix),
                np.round(np.median(d, 0), 3),
                np.round(
                    np.percentile(
                        np.linalg.norm(d - np.median(d, 0), axis=1), [50, 80]
                    ),
                    3,
                ),
            )
    return records


def bg_model(path, a, w, ref):
    # Each visit has six dithers. Approximate drizzle contributions via CON counts.
    with fits.open(path) as h:
        ctx = h["CON"].data.astype("uint32")
        names = h["HDRTAB"].data["FILENAME"]
        assert len(names) == 48 and all(
            f"jw06553001{k // 6 + 1:03}" in name for k, name in enumerate(names)
        )

    def counts(y, x):
        n = np.zeros((*x.shape, 8), "f4")
        for k in range(48):
            n[..., k // 6] += (ctx[k // 32, y, x] >> (k % 32)) & 1
        return n / np.maximum(1, n.sum(-1, keepdims=True))

    y, x = np.indices(a[::6, ::6].shape) * 6
    frac = counts(y, x)
    u, v = ref.world_to_pixel_values(*w.pixel_to_world_values(x, y))
    outer = (abs((u - 2519.5) * 0.05) > 130) | (abs((v - 1109.5) * 0.05) > 75)
    val = a[y, x]
    good = outer & np.isfinite(val) & (x > 410) & (frac.sum(-1) > 0.9)
    test = (x // 150 + 2 * (y // 150)) % 5 == 0
    mat = frac[good & ~test].astype(float)
    z = val[good & ~test].astype(float)
    # Prior for a visit with very little off-galaxy coverage. Refine with
    # differential samples straddling dither seams at low surface brightness.
    start = np.array(
        [
            np.percentile(val[~test & np.isfinite(val) & (frac[..., k] > 0.6)], 8)
            for k in range(8)
        ]
    )
    parts = [mat, np.eye(8) * 5]
    data = [z, start * 5]
    for axis in [0, 1]:
        f = frac - np.roll(frac, 3, axis)
        r = val - np.roll(val, 3, axis)
        use = (
            (np.abs(f).sum(2) > 0.18)
            & np.isfinite(r)
            & (val < np.nanpercentile(val[~test], 65))
            & (x > 440)
            & (y > 20)
            & ~test
            & ~np.roll(test, 3, axis)
        )
        parts.append(f[use].astype(float) * 3)
        data.append(r[use].astype(float) * 3)
    X = np.vstack(parts)
    Y = np.concatenate(data)
    q = start
    for _ in range(14):
        err = X @ q - Y
        s = max(0.01, np.median(abs(err[: len(z)])) * 1.4826)
        weight = 1 / np.sqrt(1 + (err / s) ** 2)
        q = np.linalg.solve(X.T @ (X * weight[:, None]), X.T @ (weight * Y))
    uniform = np.median(z)

    def loss(res):
        return float(np.median(abs(res)))

    measure = good & test
    out = {
        "offsets": q.tolist(),
        "sky_n": int(measure.sum()),
        "uniform": float(uniform),
        "outer_error": [
            loss(val[measure] - uniform),
            loss(val[measure] - frac[measure] @ q),
        ],
    }
    # Evaluate in blocks to bound RAM.
    bg = np.empty_like(a)
    for j in range(0, len(a), 100):
        yy, xx = np.indices(a[j : j + 100].shape)
        bg[j : j + 100] = counts(j + yy, xx) @ q.astype("f4")
    return bg, out


def blur(a, sigma):
    good = np.isfinite(a)

    def gauss(z):
        return cv2.GaussianBlur(
            z.astype("f4"), (0, 0), sigma, borderType=cv2.BORDER_CONSTANT
        )

    mass = gauss(good)
    return gauss(np.where(good, a, 0)) / np.maximum(mass, 1e-5), mass


def align(records, b):
    # Estimate a single translation in HST grid coordinates. Small chromatic
    # differences between MIRI filters are best measured at their common stars.
    def delta(k, l):
        ix = sorted(set(records[k]) & set(records[l]))
        d = np.array([np.subtract(records[k][i], records[l][i])[:2] for i in ix])
        return np.median(d, axis=0)

    return (
        delta(b, "F555W")
        if b in BANDS[:5]
        else delta("F770W", "F555W") + delta(b, "F770W")
    )


def prepare(root, dest, cache=None, *, flat_v4=False, hst_repaired=False):
    cv2.setNumThreads(2)
    dest.mkdir(exist_ok=False)
    originals = inputs(root)
    if flat_v4:
        originals[4:] = [root / "04_miri_flat_v4" / f"{b}_flat.fits" for b in BANDS[4:]]
    if hst_repaired:
        for i, b in enumerate(BANDS[:2]):
            originals[i] = root / "HST" / REPAIRED[b]
    paths = originals if cache is None else [cache / p.name for p in originals]
    ref = read(paths[2])[1]
    cat = catalog(root)
    records = audit(paths, cat, ref)
    outw = ref.slice((slice(0, 2220, 3), slice(0, 5040, 3)))
    outw.wcs.set()
    yy, xx = np.indices((740, 1680))
    x = xx * 3 + 1
    y = yy * 3 + 1
    assert np.allclose(
        outw.pixel_to_world_values(xx[::150], yy[::150]),
        ref.pixel_to_world_values(x[::150], y[::150]),
        rtol=0,
        atol=1e-8,
    )
    gx, gy = outw.world_to_pixel_values(cat["ra"], cat["dec"])
    dist = cKDTree(np.stack([gx, gy], 1)).query(np.stack([xx, yy], 2))[0] * 0.15
    footprint = np.ones(xx.shape, bool)
    info = {}
    cube = []
    if flat_v4:
        verified = {
            name: {"sha256": digest}
            for digest, name in (
                line.split(maxsplit=1)
                for line in (root / "04_miri_flat_v4/SHA256SUMS").read_text().splitlines()
            )
        }
    else:
        verified = json.loads((root / "00_MAST/status.json").read_text())["verified"]
    hashes = {
        Path(s).name: h
        for h, s in [
            row.split(maxsplit=1)
            for row in (root / "HST/V9_IC2163/SHA256SUMS").read_text().splitlines()
        ]
        if "recommended205/" in s
    }
    if hst_repaired:
        for p in originals[:2]:
            hashes[p.name] = listed(p.parent / "SHA256SUMS")[p.name]
    for i, (b, path) in enumerate(zip(BANDS, paths, strict=True)):
        with path.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        assert sha == (hashes[path.name] if i < 4 else verified[path.name]["sha256"])
        a, w, unit = read(path)
        sc = scale(w)
        off = align(records, b)
        width = float(np.median([s[2] for s in records[b].values()]))
        rec = {
            "file": str(originals[i]),
            "sha256": sha,
            "shift_px": off.tolist(),
            "scale": float(sc),
            "width": width,
            "nstars": len(records[b]),
        }
        if i < 4:
            assert unit == "1e-20 erg / (Angstrom s cm2)"
            flt = min((root / "HST/WFPC2/6483" / b / "01_Calibrated").glob("*flt.fits"))
            pivot = fits.getheader(flt, "SCI", 1)["PHOTPLAM"]
            factor = 1e-20 * pivot**2 / 2.99792458e18 * 1e17 / (sc / 206264.806247) ** 2
            rec.update(pivot=pivot, conversion=float(factor), pivot_file=flt.name)
            a *= factor
        else:
            assert unit == "MJy/sr"
            if flat_v4:
                rec["background"] = {"source": "MIRI_flat_v4"}
            else:
                background, model = bg_model(path, a, w, ref)
                rec["background"] = model
                a -= background
        # Empirical correction for resampling and departures from Gaussian PSFs.
        # First-pass stellar median on the registered grid with 0.60" kernels.
        pilot = (0.6222, 0.6246, 0.6210, 0.6223, 0.6510, 0.6447, 0.6396)[i]
        u, v = w.world_to_pixel_values(
            *ref.pixel_to_world_values(x + off[0], y + off[1])
        )

        def sample(q, kind=cv2.INTER_LINEAR, u=u, v=v):
            return cv2.remap(
                q, u.astype("f4"), v.astype("f4"), kind, borderMode=cv2.BORDER_CONSTANT
            )

        if (flat_v4 and i >= 4) or (hst_repaired and i < 2):
            pilot_z, pilot_mass = blur(a, np.sqrt(0.60**2 - width**2) / 2.355 / sc)
            probe = np.where(sample(pilot_mass) > 0.95, sample(pilot_z), np.nan)
            fits_star = stars(probe, outw, cat, outw)
            pilot = float(np.median([v[2] for v in fits_star.values()]))
        sigma = np.sqrt(0.60**2 - width**2 + 0.645**2 - pilot**2) / 2.355 / sc
        rec.update(sigma_px=float(sigma), pilot_fwhm=pilot)
        z, mass = blur(a, sigma)
        ok = (sample(np.isfinite(a).astype("uint8"), cv2.INTER_NEAREST) > 0) & (
            sample(mass) > 0.95
        )
        if i < 4:
            ok &= np.isfinite(a).reshape(740, 3, 1680, 3).all((1, 3))
        footprint &= ok
        data = np.where(ok, sample(z), np.nan)
        rec["valid"] = int(ok.sum())
        info[b] = rec
        cube.append(data)
        print(
            b,
            rec.get("background", ""),
            np.nanpercentile(data, [1, 10, 50, 90, 99]),
            flush=True,
        )
    cube = np.stack(cube)
    matched = {b: stars(a, outw, cat, outw) for b, a in zip(BANDS, cube)}
    for b, r in matched.items():
        other = matched["F555W"]
        delta = (
            np.array([np.subtract(r[i], other[i])[:2] for i in set(r) & set(other)])
            * 0.15
        )
        info[b].update(
            fwhm_final=float(np.median([v[2] for v in r.values()])),
            n_final=len(r),
            dr_final=float(np.median(np.linalg.norm(delta, axis=1))),
            n_pair=len(delta),
        )
        print(b, info[b]["fwhm_final"], info[b]["dr_final"], flush=True)
    (dest / "grid.json").write_text(json.dumps(info, indent=2, allow_nan=False))
    hdr = outw.to_header()
    hdr["BUNIT"] = "MJy/sr"
    hdr["PSFTARG"] = 0.645
    hd = fits.HDUList(
        [fits.PrimaryHDU()]
        + [fits.ImageHDU(a, hdr, name=b) for b, a in zip(BANDS, cube)]
        + [
            fits.ImageHDU(
                footprint.astype("uint8"), outw.to_header(), name="FOOTPRINT"
            ),
            fits.ImageHDU(dist.astype("f4"), outw.to_header(), name="GAIA_ARC"),
        ]
    )
    hd.writeto(dest / "analysis.fits", checksum=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("cache", type=Path, nargs="?")
    parser.add_argument("--flat-v4", action="store_true")
    parser.add_argument("--hst-repaired", action="store_true")
    prepare(**vars(parser.parse_args()))
