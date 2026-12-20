"""N159 stellar profiles. Refit only the central join of confirmed diffraction rays."""

from pathlib import Path

import cv2 as cv
import numpy as np
from astropy.io import fits


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def axes(v, x, y):
    th = np.radians(np.arange(0, 360, 60, dtype="f") + 5.15)[:, None]
    r = np.arange(23, dtype="f")[None, :]
    return np.median(
        cv.remap(
            v,
            np.float32(x + r * np.cos(th)),
            np.float32(y + r * np.sin(th)),
            cv.INTER_LINEAR,
        ),
        axis=0,
    )


def blend(a, x, y, source):
    i, j = round(x), round(y)
    sy, sx = slice(j - 25, j + 26), slice(i - 25, i + 26)
    v = a[sy, sx]
    if v.shape != (51, 51):
        return
    yy, xx = np.indices(v.shape, dtype="f")
    yy -= y - j + 25
    xx -= x - i + 25
    r = np.hypot(xx, yy)
    if not np.isfinite(v[r < 20]).all():
        return
    sampled = np.nan_to_num(v)
    angle = np.radians([5.15, 65.15, 125.15, 155.15])
    rho = np.abs(
        np.sin(angle[:, None, None]) * xx - np.cos(angle[:, None, None]) * yy
    ).astype("f")
    # radial background from the regions between measured diffraction axes
    radius = np.arange(23, dtype="f")
    theta = np.linspace(0, 2 * np.pi, 288, endpoint=False, dtype="f")[:, None]
    vals = cv.remap(
        sampled,
        (25 + x - i + radius * np.cos(theta)).astype("f"),
        (25 + y - j + radius * np.sin(theta)).astype("f"),
        cv.INTER_LINEAR,
    )
    peak = np.percentile(vals[:, 4], 50)
    prof = axes(v, x - i + 25, y - j + 25)
    if np.max(prof[8:12]) <= 1.05 * np.min(prof[5:8]):
        return
    if not (peak > 0):
        return
    wing = np.percentile(vals, 24, axis=0)
    # Smooth log halo from r=4 to the locally measured r=15.
    z = np.log(np.maximum(wing, 1.0e-6))
    z[4:16] = np.convolve(z[2:18], np.array([1, 4, 6, 4, 1]) / 16, mode="valid")
    floor = np.exp(np.interp(r, radius, z))
    # Fit an independent endpoint from both sides of each measured axis.
    th = np.float32(np.r_[angle, angle + np.pi])[:, None]
    rr = radius[14:19][None, :]
    end = cv.remap(
        v,
        (25 + x - i + rr * np.cos(th)).astype("f"),
        (25 + y - j + rr * np.sin(th)).astype("f"),
        cv.INTER_LINEAR,
    )
    end = np.median(end * np.exp(0.19 * (rr - 16)), axis=1)
    end = np.minimum(end[:4], end[4:]) * 1.13
    scale = np.median(end[:3])
    end[:3] = np.clip(end[:3], 0.56 * scale, 1.45 * scale)
    end = np.clip(end, 0.004 * peak, 0.59 * peak)
    norm = np.clip((r - 4) / 12, 0, 1)
    outer = peak * np.exp(np.log(end[:, None, None] / peak) * norm)
    space = np.exp(
        -0.5 * (rho / (0.80 + 0.0015 * r + 0.34 * smooth((14 - r) / 8))) ** 2
    )
    space[3] *= 0.66
    target = floor + np.max(space * np.maximum(outer - floor, 0), axis=0)
    # Keep unrelated point sources by finding them before spike modelling.
    orig = np.nan_to_num(source[sy, sx])
    g = cv.GaussianBlur(orig, (9, 9), 1.7)
    pk = (
        (cv.dilate(orig, np.ones((5, 5), "B")) == orig)
        & (r > 5)
        & (orig > 1.75 * g + 1.0)
    )
    protect = cv.GaussianBlur(
        cv.dilate(pk.astype("f"), cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))),
        (7, 7),
        1.0,
    )
    wt = smooth((r - 3.45) / 1.9) * smooth((17.5 - r) / 4.5) * (1 - protect)
    trial = v + wt * (target - v)
    new = axes(trial, x - i + 25, y - j + 25)
    if np.max(new[8:12]) / np.min(new[5:8]) < np.max(prof[8:12]) / np.min(prof[5:8]):
        v[:] = trial


def produce(root, cache, out):
    from shutil import copyfile

    cv.setNumThreads(4)
    out.mkdir(exist_ok=True)
    cache.mkdir(exist_ok=True)
    src = root / "17_N159_stars"
    for name in ("Stars_L.fits", "Stars_RGB.fits", "Stars_L_before.fits"):
        target = cache / name
        if not target.exists():
            copyfile(
                (root / "16_N159_linear" if "before" in name else src) / name, target
            )
    cat = np.loadtxt(src / "spikes.csv", delimiter=",")
    a = np.multiply(fits.getdata(cache / "Stars_L.fits", memmap=True), 1e6, dtype="f")
    base = np.multiply(
        fits.getdata(cache / "Stars_L_before.fits", memmap=True), 1e6, dtype="f"
    )
    edits = []
    for row in cat:
        x, y = row[:2]
        i, j = round(x), round(y)
        v = a[j - 54 : j + 55, i - 54 : i + 55]
        ref = v.copy()
        blend(a, x, y, base)
        if not np.array_equal(v, ref, equal_nan=True):
            edits.append([x, y, np.sum(v < ref)])
    del base
    # Protect the catalogued centres, including any crossings between footprints.
    old = fits.getdata(cache / "Stars_L.fits", memmap=True)
    ref = old.astype("f") * 1e6
    pts = np.vstack([cat[:, :2], np.loadtxt(src / "isolated.csv", delimiter=",")])
    u, v = np.rint(pts).astype(int).T
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            a[v + dy, u + dx] = ref[v + dy, u + dx]
    i, j = np.where((a != ref) & np.isfinite(ref) & (ref > 0))
    assert np.array_equal(np.isfinite(a), np.isfinite(ref))
    gain = a[i, j] / ref[i, j]
    # Limit amplification in very low-signal gaps, and keep positive values.
    gain = np.clip(gain, 0.05, 4)
    a[i, j] = ref[i, j] * gain

    def profiles(z):
        result = []
        for x, y, *_ in cat:
            cx, cy = round(x), round(y)
            result.append(
                axes(z[cy - 25 : cy + 26, cx - 25 : cx + 26], x - cx + 25, y - cy + 25)
            )
        return np.stack(result)

    before, after = profiles(ref), profiles(a)
    np.savez(cache / "radial.npz", before=before, after=after)
    for label, z in [("before", before), ("after", after)]:
        contrast = z[:, 8:12].max(1) / z[:, 5:8].min(1)
        for sl in (slice(0, 599), slice(599, None)):
            print(
                label,
                sl,
                "dip > 5%",
                sum(contrast[sl] > 1.05),
                "median ratio",
                np.median(contrast[sl]),
            )
        print("example", z[655, 4:17].round(2))
    print("gain percentiles", np.percentile(gain, [0, 1, 10, 50, 90, 99, 100]))
    print("sources and pixels", len(edits), len(i), flush=True)
    np.savetxt(
        out / "wing_centres.csv",
        np.array(edits)[:, :2],
        delimiter=",",
        header="x_zero,y_zero",
        fmt="%.5f",
    )
    np.savez(cache / "edits.npz", y=i, x=j, gain=gain)
    del a, ref, old
    for label in ["Stars_L", "Stars_RGB"]:
        h = fits.getheader(cache / (label + ".fits"))
        h["HISTORY"] = (
            "N159 test variant. Inner spike profile rejoined, r < 17.5 pixels."
        )
        h["HISTORY"] = "Same relative scale as 17_N159_stars. No photometry."
        original = fits.getdata(cache / (label + ".fits"), memmap=True)
        tmp = out / (label + ".part")
        with fits.StreamingHDU(str(tmp), h) as stream:
            for plane in [original] if original.ndim == 2 else original:
                z = plane.astype("f")
                z[i, j] *= gain
                assert np.array_equal(z[v, u], plane[v, u], equal_nan=True)
                for y in range(0, len(z), 256):
                    stream.write(z[y : y + 256])
                del z
        tmp.replace(out / (label + ".fits"))
        print("export", label, flush=True)


if __name__ == "__main__":
    import sys

    produce(*map(Path, sys.argv[1:]))
