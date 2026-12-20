"""Taper only inter-ray emission near N159 star cores on the v3 linear grid."""

import argparse
import shutil
from pathlib import Path

import cv2 as cv
import numpy as np
from astropy.io import fits
from n159_soft_wings import axes, smooth


def gap(v, x, y):
    # The short fourth pair bisects two sectors and is not background.
    theta = np.deg2rad([35.15, 95.15, 215.15, 275.15])[:, None]
    r = np.arange(4, 22)[None, :]
    return np.median(
        cv.remap(
            v,
            np.float32(x + r * np.cos(theta)),
            np.float32(y + r * np.sin(theta)),
            cv.INTER_LINEAR,
        ),
        axis=0,
    )


def rebound(a):
    return np.max(a[8:12]) / np.maximum(np.min(a[5:8]), 1.0e-6)


def blend(v, raw, x, y, power, guard):
    # x,y in local 51-pixel square, close to (25,25).
    yy, xx = np.indices(v.shape, dtype="f")
    yy -= y
    xx -= x
    r = np.hypot(xx, yy)
    if not np.isfinite(v[r < 21]).all():
        return v
    # Skip ambiguous centres (saturation or two comparably bright peaks).
    if np.max(raw[(r > 3.5) & (r < 10)]) > 0.8 * np.max(raw[r <= 2]):
        return v
    prior = gap(v, x, y)
    depth = 2.10 * (1 - smooth((np.log10(power) - 3.72) / 0.74))
    depth *= 1 - smooth((np.log10(max(prior[2], 1)) - 2.53) / 0.5)
    if depth < 0.04:
        return v
    theta = np.deg2rad(np.array([5.15, 65.15, 125.15, 155.15], dtype="f"))[
        :, None, None
    ]
    rho = abs(yy * np.cos(theta) - xx * np.sin(theta))
    # Preserve the central samples on all axes, narrow only the shoulders.
    axial = np.exp(-0.5 * (np.maximum(rho - 0.47, 0) / 0.83) ** 2)
    axial[3] *= 0.78
    sector = 1 - axial.max(0)
    # Gradually relax attenuation as the underlying halo fades.
    radial = smooth((r - 2.95) / 3.0) * smooth((20 - r) / 14)
    a = np.nan_to_num(raw)
    other = (
        (cv.dilate(a, np.ones((5, 5), "B")) == a)
        & (r > 4)
        & (a > 1.75 * cv.GaussianBlur(a, (9, 9), 1.7) + 1)
    )
    protect = cv.GaussianBlur(
        cv.dilate(
            other.astype("f"), cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))
        ),
        (7, 7),
        1.0,
    )
    weight = radial * sector * (1 - np.maximum(protect, guard))
    # Reduce the change if the radial seam reappears in an axis or gap.
    for scale in [1, 0.8, 0.6, 0.4, 0.2]:
        trial = v * np.exp(-np.float32(depth * scale) * weight)
        if rebound(axes(trial, x, y)) > 1.05:
            continue
        g = gap(trial, x, y)
        if np.any(
            g[3:14]
            > np.maximum(1.04 * prior[3:14] / np.maximum(prior[2:13], 0.001), 1.055)
            * g[2:13]
        ):
            continue
        return trial
    return v


def fit(root, t):
    cv.setNumThreads(4)
    ref = root / "17_N159_stars"
    cat = np.loadtxt(ref / "spikes.csv", delimiter=",")
    pts = np.vstack([cat[:, :2], np.loadtxt(ref / "isolated.csv", delimiter=",")])
    base = fits.getdata(t / "Stars_L.fits", memmap=True).astype("f") * 1.0e6
    raw = fits.getdata(t / "Stars_L_before.fits", memmap=True).astype("f") * 1.0e6
    x, y = np.rint(pts).astype(int).T
    mask = np.zeros(base.shape, "B")
    for i in range(-2, 3):
        for j in range(-2, 3):
            mask[y + i, x + j] = 1
    results = []
    gains = np.ones(base.shape, "f")
    for n, row in enumerate(cat):
        px, py = row[:2]
        x0, y0 = round(px) - 25, round(py) - 25
        sl = np.s_[y0 : y0 + 51, x0 : x0 + 51]
        p = base[sl]
        q = blend(p, raw[sl], px - x0, py - y0, np.median(row[-3:]), mask[sl])
        if np.any(q < p):
            np.minimum(
                gains[sl],
                np.divide(q, p, out=np.ones_like(q), where=p > 0),
                out=gains[sl],
            )
            results.append(n)
    del raw
    assert np.all(gains[y, x] == 1.0)
    yy, xx = np.where(gains != 1)
    f = gains[yy, xx]
    assert np.min(f) > 0 and np.max(f) <= 1
    np.savez(t / "test.npz", x=xx, y=yy, f=f, ids=results)
    stats = []
    for n, row in enumerate(cat):
        x0, y0 = round(row[0]) - 25, round(row[1]) - 25
        x, y = row[0] - x0, row[1] - y0
        sl = np.s_[y0 : y0 + 51, x0 : x0 + 51]
        p = base[sl]
        q = p * gains[sl]
        stats.append(
            [
                (
                    rebound(axes(v, x, y)),
                    np.median(gap(v, x, y)[2:6]),
                    np.median(axes(v, x, y)[6:10]),
                )
                for v in (p, q)
            ]
        )
    stats = np.array(stats)
    print(
        "modified",
        len(results),
        "pixels",
        len(f),
        "rebound",
        np.sum(stats[:, :, 0] > 1.05, axis=0),
    )
    print("example", stats[655])
    print(
        "median ratios",
        np.median(stats[results, 1, 1:] / stats[results, 0, 1:], axis=0),
    )
    print("max rebounds", stats[:, :, 0].max(0))
    assert not np.any(stats[:, 1, 0] > 1.05)
    np.save(t / "stats.npy", stats)


def export(root, t, out):
    e = np.load(t / "test.npz")
    y, x, f = e["y"], e["x"], e["f"]
    cat = np.loadtxt(root / "17_N159_stars/spikes.csv", delimiter=",")
    np.savetxt(
        out / "centres.csv",
        cat[e["ids"], :2],
        delimiter=",",
        header="x_zero,y_zero",
        fmt="%.6f",
    )
    for name in ("Stars_L", "Stars_RGB"):
        path = t / (name + ".fits")
        h = fits.getheader(path)
        h["HISTORY"] = (
            "N159 v4: gradient between spikes, central 3 px and r >= 20 unchanged."
        )
        h["HISTORY"] = "Relative display layer. No rotation, no display transfer."
        a = fits.getdata(path, memmap=True)
        tmp = out / (name + ".part")
        with fits.StreamingHDU(str(tmp), h) as stream:
            for plane in [a] if a.ndim == 2 else a:
                b = plane.astype("f")
                b[y, x] *= f
                for i in range(0, len(b), 320):
                    stream.write(b[i : i + 320])
                del b
        tmp.replace(out / (name + ".fits"))
        print("wrote", name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.cache.mkdir()
    args.out.mkdir()
    for file in ("Stars_L", "Stars_RGB", "Stars_L_before"):
        folder = "16_N159_linear" if file.endswith("before") else "18_N159_stars"
        shutil.copyfile(
            args.root / folder / (file + ".fits"), args.cache / (file + ".fits")
        )
    fit(args.root, args.cache)
    export(args.root, args.cache, args.out)
