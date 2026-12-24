"""IC 2163 MIRI v2 residual checks. No science files are modified."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.interpolate import RectBivariateSpline

from scripts.ic2163_miri_check import BANDS, source


def mapping(ref, w, ys, xs, *, inverse=None):
    # Sample the smooth WCS on a mesh, checking held-out pixel coordinates.
    transform = inverse or w.world_to_pixel_values

    def grid(t):
        return np.linspace(t.start, t.stop - 1, 2 + (t.stop - t.start) // 24)

    yy, xx = grid(ys), grid(xs)
    u, v = transform(*ref.pixel_to_world_values(*np.meshgrid(xx, yy)))
    y, x = np.arange(ys.start, ys.stop), np.arange(xs.start, xs.stop)
    a, b = [
        RectBivariateSpline(yy, xx, q)(y, x).astype("f4" if inverse is None else "f8")
        for q in (u, v)
    ]
    test = np.s_[11::61, 9::67]
    tx, ty = transform(*ref.pixel_to_world_values(*np.meshgrid(x[9::67], y[11::61])))
    assert np.max(np.hypot(a[test] - tx, b[test] - ty)) < 0.01
    return a, b


def remap(a, coords):
    return cv2.remap(
        a,
        *coords,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=float("nan"),
    )


def cutout(w, ref, shape):
    edges = np.linspace(0, 1, 21)
    x, y = [
        np.array([edges, 1 - edges, edges * 0, edges * 0 + 1]).ravel() * size
        for size in (1032, 1024)
    ]
    x, y = ref.world_to_pixel_values(*w.pixel_to_world_values(x, np.roll(y, 42)))
    return tuple(
        slice(max(0, int(z.min()) - 3), min(limit, int(z.max()) + 5))
        for z, limit in zip((y, x), shape)
    )


def project(root, d, cache=None):
    d.mkdir()
    ref = WCS(fits.getheader(source(root, BANDS[0], "official"), "SCI"))
    shape = (2090, 2984)
    full = (slice(0, shape[0]), slice(0, shape[1]))
    hdr = ref.to_header()
    fits.PrimaryHDU(header=hdr).writeto(d / "wcs.fits")
    for b in BANDS:
        print("project", b, flush=True)
        for ver in ["v2", "official"]:
            p = source(root, b, ver)
            with fits.open(p) as h:
                image = h["SCI"] if ver == "official" else h[0]
                a = image.data.astype("f4")
                if "WHT" in h:
                    a[h["WHT"].data <= 0] = np.nan
                np.save(
                    d / f"{b}_{ver}", remap(a, mapping(ref, WCS(image.header), *full))
                )
        folder = source(root, b, "v2").parent
        offsets = json.loads(next(folder.glob("_bg_offsets_cache*.json")).read_text())[
            "offsets"
        ]
        assert len(offsets) == 48
        sums = np.zeros((2, *shape), "f4")
        counts = np.zeros((2, *shape), "u1")
        visits = np.zeros(shape, "u1")
        for i, (name, level) in enumerate(sorted(offsets.items())):
            assert (
                name.startswith(f"jw06553001{i // 6 + 1:03d}_")
                and f"_{i % 6 + 1:05d}_mirimage" in name
            )
            with fits.open((cache or folder) / name) as h:
                image = h[0] if cache else h["SCI"]
                w = WCS(image.header)
                a = image.data.astype("f4")
                if not cache:
                    a[h["DQ"].data != 0] = np.nan
            sl = cutout(w, ref, shape)
            z = remap(a - level, mapping(ref, w, *sl))
            good = np.isfinite(z)
            visits[sl][good] |= 1 << (i // 6)
            idx = (i % 2, *sl)
            sums[idx] += np.nan_to_num(z)
            counts[idx] += good
        print("coverage", np.bincount(counts.sum(0, dtype=int).ravel()), flush=True)
        np.save(d / f"{b}_count", counts)
        np.save(d / f"{b}_visits", visits)
        np.save(
            d / f"{b}_halves",
            np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0),
        )


def smooth(z, mask, sigma):
    def blur(a):
        return cv2.GaussianBlur(a.astype("f4"), (0, 0), sigma)

    w = blur(mask)
    return np.where(w > 0.15, blur(np.where(mask, z, 0)) / np.maximum(w, 0.15), np.nan)


def mad(z):
    return float(1.4826 * np.nanmedian(np.abs(z - np.nanmedian(z))))


def span(z):
    lo, hi = np.percentile(z, [5, 95])
    return float(hi - lo)


def load(d, b, k):
    return np.load(d / f"{b}_{k}.npy", mmap_mode="r")


def blank(root, d):
    from scripts.ic2163_grid import catalog

    ref = WCS(fits.getheader(d / "wcs.fits"), naxis=2)
    hst = WCS(fits.getheader(root / "HST/V9_IC2163/recommended205/F555W.fits", "SCI"))
    shape = load(d, BANDS[0], "v2").shape
    _, v = mapping(ref, hst, *[slice(0, n) for n in shape])
    ry = (v - 1109.5) * 0.05
    y, x = np.ogrid[: shape[0], : shape[1]]
    good = (x > 480) & (x < 2810) & (y > 138) & (y < 1950)
    stars = np.zeros(shape, "u1")
    cat = catalog(root)
    for u, v in zip(*ref.world_to_pixel_values(cat["ra"], cat["dec"])):
        cv2.circle(stars, (round(u), round(v)), 20, 1, -1)
    for b in BANDS:
        z = load(d, b, "v2")
        valid = np.isfinite(z)
        good &= (
            valid
            & np.isfinite(load(d, b, "official"))
            & (load(d, b, "count").sum(0) >= 3)
        )
        diff = smooth(z, valid, 2) - smooth(z, valid, 12)
        bright = diff > 5 * mad(diff[valid & (abs(ry) > 85)])
        stars |= cv2.dilate(
            bright.astype("u1"), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        )
    return good & (stars == 0), ry


def cells(z, mask, ry, n=64):
    rows = []
    for i in range(0, len(z) - n + 1, n):
        for j in range(0, z.shape[1] - n + 1, n):
            sl = np.s_[i : i + n, j : j + n]
            m = mask[sl] & np.isfinite(z[sl])
            if m.mean() < 0.5:
                continue
            y, x = np.nonzero(m)
            rows.append(
                [
                    j + x.mean(),
                    i + y.mean(),
                    float(np.median(ry[sl][m])),
                    np.median(z[sl][m]),
                ]
            )
    return np.array(rows)


def fit_plane(t):
    x, y, _, z = t.T
    a = np.column_stack([(x - 1500) / 1000, (y - 1050) / 1000, np.ones(len(x))])
    if np.linalg.matrix_rank(a) < 3:
        raise ValueError("Insufficient sky geometry for a plane")
    w = np.ones(len(x))
    for _ in range(10):
        p = np.linalg.lstsq(a * w[:, None], z * w, rcond=None)[0]
        e = z - a @ p
        w = 1 / np.hypot(1, e / max(1.5 * mad(e), 1e-6))
    return p


def plane(p, x, y):
    return p[2] + p[0] * ((x - 1500) / 1000) + p[1] * ((y - 1050) / 1000)


def plane_stats(t):
    x, y, side, z = t.T
    p = fit_plane(t)
    e = z - plane(p, x, y)
    return {
        "n": len(x),
        "upper": float(np.median(z[side < 0])),
        "lower": float(np.median(z[side > 0])),
        "delta": float(np.median(z[side < 0]) - np.median(z[side > 0])),
        "p95_p05": span(z),
        "plane_slope_per_1k": p[:2].tolist(),
        "residual_span": span(e),
        "residual_mad": mad(e),
    }


def direction(z, mask):
    # Band-pass to suppress smooth sky and single-pixel noise. Compare disjoint
    # pixel pairs in the two directions at separations greater than the filter.
    use = mask & np.isfinite(z)
    f = smooth(z, use, 1.3) - smooth(z, use, 9)
    use &= np.isfinite(f)
    x = np.clip(f, -4 * mad(f[use]), 4 * mad(f[use]))
    out = {"filtered_mad": mad(x[use])}
    for axis, name in [(0, "vertical"), (1, "horizontal")]:
        rho = []
        cov = []
        m = use if axis == 0 else use.T
        q = x if axis == 0 else x.T
        for lag in (40, 56, 72, 88):
            ok = m[lag:] & m[:-lag]
            a = q[lag:][ok]
            b = q[:-lag][ok]
            cross = np.cov(a, b)
            cov.append(float(cross[0, 1]))
            rho.append(float(cross[0, 1] / np.sqrt(cross[0, 0] * cross[1, 1])))
        out[name] = {
            "rho": float(np.mean(rho)),
            "lags": rho,
            "coherent_rms": float(np.sqrt(max(0, np.mean(cov)))),
        }
    return out, f


def evaluate(root, d, out):
    out.mkdir()
    base, ry = blank(root, d)
    mask = base & (abs(ry) > 85)
    np.save(d / "mask", mask)
    np.save(d / "side", ry)
    results = {}
    for b in BANDS:
        print(b, flush=True)
        odd, even = load(d, b, "halves")
        pair = np.minimum(*load(d, b, "count")) >= 1
        data = {
            "v2": load(d, b, "v2"),
            "official": load(d, b, "official"),
            "odd": odd,
            "even": even,
            "split": (odd - even) * 0.5,
        }
        r = {}
        for k, z in data.items():
            m = mask if k in ("v2", "official") else mask & pair
            t = cells(z, m, ry)
            st = plane_stats(t)
            a, f = direction(z, m)
            r[k] = {"sky": st, "stripes": a}
            print(
                k,
                "sky",
                np.round(
                    [
                        st[q]
                        for q in (
                            "n",
                            "upper",
                            "lower",
                            "delta",
                            "p95_p05",
                            "residual_span",
                        )
                    ],
                    4,
                ),
                "stripes",
                np.round(
                    [a["filtered_mad"]]
                    + [
                        a[key][q]
                        for key in ["vertical", "horizontal"]
                        for q in ("rho", "coherent_rms")
                    ],
                    4,
                ),
                flush=True,
            )
            if k in ("v2", "official", "split"):
                np.save(d / f"{b}_{k}_hp", np.where(m, f, np.nan))
                np.savetxt(
                    out / f"{b}_{k}.csv",
                    t,
                    delimiter=",",
                    header="x,y,HST_y_arcsec,median_MJy_sr",
                    comments="",
                )
        r["limits"] = {}
        for cut in [75, 85, 95]:
            s = plane_stats(cells(data["v2"], base & (abs(ry) > cut), ry))
            r["limits"][cut] = s["delta"]
        print("cuts", r["limits"], flush=True)
        for name, use in [("upper", ry < 0), ("lower", ry > 0)]:
            r[name] = direction(data["v2"], mask & use)[0]
        results[b] = r
    (out / "measurements.json").write_text(
        json.dumps(results, allow_nan=False, indent=2)
    )
    return results


def compare(root, d, out, trial):
    from scripts.ic2163_miri_check import POINTS

    ref = WCS(fits.getheader(d / "wcs.fits"), naxis=2)
    wp = WCS(fits.getheader(source(root, "F770W", "v1")))
    mask = np.load(d / "mask.npy")
    side = np.load(d / "side.npy")
    rec = json.loads((out / "measurements.json").read_text())
    for b in BANDS:
        p = trial / (b + "_columns.fits")
        with fits.open(p) as h:
            assert all(
                hdu.verify_checksum() == 1 and hdu.verify_datasum() == 1 for hdu in h
            )
            assert np.array_equal(
                np.isfinite(h[0].data), np.isfinite(fits.getdata(source(root, b, "v2")))
            )
            assert np.array_equal(np.isfinite(h[0].data), np.isfinite(h["REPLAY"].data))
            replay = np.nanpercentile(abs(h["REPLAY"].data), [50, 95, 99, 99.9])
            v = remap(
                h[0].data.astype("f4"),
                mapping(ref, WCS(h[0].header), slice(0, 2090), slice(0, 2984)),
            )
        old = load(d, b, "v2")
        change = v - old
        st = plane_stats(cells(v, mask, side))
        stat, hp = direction(v, mask)
        np.save(d / (b + "_trial_hp"), np.where(mask, hp, np.nan))
        np.save(d / (b + "_trial"), v)
        print(b, st, stat, flush=True)
        pt = {}
        for k, (x, y) in POINTS.items():
            u, t = ref.world_to_pixel_values(*wp.pixel_to_world_values(x, y))
            yy, xx = np.ogrid[:2090, :2984]
            pt[k] = float(np.nanmedian(change[np.hypot(yy - t, xx - u) < 22]))
        low = smooth(change, np.isfinite(change), 20)
        broad = np.nanpercentile(low, [0.1, 1, 50, 99, 99.9]).tolist()
        profiles = json.loads((trial / f"{b}_offsets.json").read_text())
        scores = [a[0] for a in profiles.values()]
        details = {
            "sky": st,
            "stripes": stat,
            "change": pt,
            "broad_change": broad,
            "replay_p50_95_99_999": replay.tolist(),
            "median_split_score": float(np.median(scores)),
            "n_applied": sum(int(np.any(a[1])) for a in profiles.values()),
        }
        for label, region in [("upper", side < 0), ("lower", side > 0)]:
            details[label] = direction(v, mask & region)[0]
        rec[b]["trial"] = details
        print("change", pt, "broad", broad, flush=True)
    (out / "comparison.json").write_text(json.dumps(rec, indent=2, allow_nan=False))


if __name__ == "__main__":
    cv2.setNumThreads(2)
    {"project": project, "evaluate": evaluate, "compare": compare}[sys.argv[1]](
        *map(Path, sys.argv[2:])
    )
