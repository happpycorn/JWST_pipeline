"""Display-only N159 stellar luminance. Input is the full Siril / StarNet sequence."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from astropy.io import fits
from scipy import ndimage

# Sampled centroid offsets relative to F115W. Pixel coordinates in FITS array order
# with x increasing along columns. The affine part is per 5000 pixels.
SHIFTS = [
    (0, 0, 0, 0, 0, 0),
    (-0.003, 0.004, 0.006, -0.04, 0.002, 0.001),
    (0.186, 0.124, 0.014, 0.012, -0.07, -0.009),
]
BANDS = ("F115W", "F140M", "F210M")


def combine(work, cache):
    raw = [fits.open(work / f"R_{i:05}.fits", memmap=True) for i in range(1, 4)]
    blank = [
        fits.open(work / f"starless_R_{i:05}.fits", memmap=True) for i in range(1, 4)
    ]
    shape = raw[0][0].data.shape
    for files in (raw, blank):
        for hd, band in zip(files, BANDS):
            if (
                hd[0].header["FILENAME"] != f"aligned_{band}.fits"
                or hd[0].data.shape != shape
            ):
                raise ValueError(f"Unexpected grid or filter for {band}")
    if shape != (16170, 14957):
        raise ValueError("Shifts are specific to the full N159 canvas")
    ny, nx = shape
    base = np.lib.format.open_memmap(cache, mode="w+", shape=shape, dtype="f")
    for start in range(0, ny, 256):
        y0, y1 = max(0, start - 4), min(ny, start + 260)
        y, x = np.indices((y1 - y0, nx), dtype="f")
        u, v = (x - 7500) / 5000, (y + y0 - 8000) / 5000
        weighted, weight = 0.0, 0.0
        for i, gain in enumerate((0.58, 0.32, 0.10)):
            a = raw[i][0].data[y0:y1].astype("f")
            b = blank[i][0].data[y0:y1].astype("f")
            valid = (a != 0) & np.isfinite(a) & np.isfinite(b)
            t = np.where(valid, (a - b) * 1e6, 0)
            if i:
                dx, dy, xx, xy, yx, yy = SHIFTS[i]
                mx, my = x + dx + u * xx + v * yx, y + dy + u * xy + v * yy
                t = cv.remap(t, mx, my, cv.INTER_CUBIC)
                valid = cv.remap(valid.astype("B"), mx, my, cv.INTER_NEAREST) > 0
            else:
                coverage = valid
            weighted += gain * np.maximum(t, 0) * valid
            weight += gain * valid
        result = np.where(coverage, weighted / np.maximum(weight, 0.001), np.nan)
        base[start : start + 256] = result[start - y0 : start - y0 + 256]
    base.flush()
    for h in raw + blank:
        h.close()


def candidates(base):
    ny, nx = base.shape
    # Find bright, extended diffraction patterns, including saturated cores.
    small = np.zeros((ny // 8, nx // 8), "f")
    for j in range(0, ny // 8, 64):
        t = np.nan_to_num(base[8 * j : 8 * min(ny // 8, j + 64), : nx // 8 * 8])
        small[j : j + 64] = cv.resize(
            np.minimum(t, 2000), (nx // 8, t.shape[0] // 8), interpolation=cv.INTER_AREA
        )
    power = cv.GaussianBlur(small, (9, 9), 1.4)
    y, x = np.where((power == cv.dilate(power, np.ones((11, 11), "B"))) & (power > 40))
    return np.array(
        [
            (x[i] * 8 + 4, y[i] * 8 + 4, power[y[i], x[i]])
            for i in np.argsort(power[y, x])[::-1]
        ]
    )


def center(a, x, y):
    for radius in [25, 16, 10]:
        i, j = round(x), round(y)
        p = a[j - radius : j + radius + 1, i - radius : i + radius + 1]
        yy, xx = np.indices(p.shape)
        win = np.exp(
            -((xx + i - radius - x) ** 2 + (yy + j - radius - y) ** 2)
            / (0.7 * radius**2)
        )
        weight = np.minimum(np.nan_to_num(p), 1200) * win
        if weight.sum() == 0:
            return x, y
        x = i - radius + (xx * weight).sum() / weight.sum()
        y = j - radius + (yy * weight).sum() / weight.sum()
    return x, y


# Array row order is FITS bottom to top. Registered N159 roll, checked against
# all three pairs of main spikes and the fainter transverse support spike.
ANGLES = np.radians([5.15, 65.15, 125.15, 155.15])


def profiles(p, cx, cy, radius):
    """Fold opposite rays to reject companions and measure a smooth radial envelope."""
    r = np.arange(radius, dtype="f")
    offset = np.arange(-16, 17, dtype="f")[:, None]
    traces = []
    for theta in ANGLES:
        cs, sn = np.float32(np.cos(theta)), np.float32(np.sin(theta))
        sides = []
        for sign in (-1, 1):
            strip = cv.remap(
                p,
                np.float32(cx + sign * (r * cs - offset * sn)),
                np.float32(cy + sign * (r * sn + offset * cs)),
                cv.INTER_LINEAR,
            )
            sides.append(strip)
        folded = np.minimum(*sides)
        halo = np.median(folded[np.abs(offset[:, 0]) > 11], axis=0)
        signal = np.maximum(folded[9:24].sum(axis=0) - 15 * halo, 0)
        traces.append(ndimage.gaussian_filter1d(ndimage.median_filter(signal, 9), 4))
    return np.stack(traces)


def transform(a, x, y, power, *, output, spikes, sources, min_axis=6, median_axis=18):
    # Fit only stars with repeated diffraction in all three main directions.
    x, y = center(a, float(x), float(y))
    radius = int(np.clip(11 * np.sqrt(power), 74, 445))
    xi, yi = round(x), round(y)
    sy = slice(max(0, yi - radius), yi + radius + 1)
    sx = slice(max(0, xi - radius), xi + radius + 1)
    raw = a[sy, sx]
    p = np.nan_to_num(raw)
    cx, cy = x - sx.start, y - sy.start
    traces = profiles(p, cx, cy, radius)
    strength = np.median(traces[:3, 19:36], axis=1)
    if min(strength) < min_axis or np.median(strength) < median_axis:
        return
    yy, xx = np.indices(p.shape, dtype="f")
    xx -= cx
    yy -= cy
    r = np.hypot(xx, yy)
    k = np.minimum(r.astype(int), radius - 1)
    # Smooth over the measured radial fringes. Keep the narrower transverse
    # profile only where bilateral signal is present.
    radial = np.arange(radius)
    rays = np.zeros_like(p)
    support = np.zeros_like(p)
    for theta, trace in zip(ANGLES, traces):
        cross = np.abs(yy * np.float32(np.cos(theta)) - xx * np.float32(np.sin(theta)))
        trace = (
            ndimage.gaussian_filter1d(trace * (radial + 5) ** 1.8, 7)
            / (radial + 5) ** 1.8
        )
        trace = np.minimum.accumulate(trace[8:])[np.maximum(0, k - 8)].astype("f")
        sigma = 0.76 + 0.0008 * r
        rays += (
            0.46
            * trace
            / np.maximum(2.507 * sigma, 1)
            * np.exp(-0.5 * (cross / sigma) ** 2)
        )
        support = np.maximum(support, np.clip((14 + 0.025 * r - cross) / 7, 0, 1))
    # Protect compact neighbours using a local maximum above their halo.
    peak = cv.dilate(p, np.ones((7, 7), "B"))
    smooth = cv.GaussianBlur(p, (0, 0), 3)
    companion = (p == peak) & (p > smooth * 2.7 + 6) & (r > 10)
    protect = cv.GaussianBlur(
        cv.dilate(
            companion.astype("f"), cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9))
        ),
        (0, 0),
        1.6,
    )
    # Measure the underlying azimuthal halo to avoid carving dark troughs.
    phi = np.arange(256, dtype="f")[:, None] * (2 * np.pi / 256)
    ring = cv.remap(
        p,
        np.float32(cx + radial * np.cos(phi)),
        np.float32(cy + radial * np.sin(phi)),
        cv.INTER_LINEAR,
    )
    level = np.percentile(ring, 38, axis=0)
    halo = (
        ndimage.gaussian_filter1d(level * (radial + 3) ** 2, 4) / (radial + 3) ** 2
    )[k].astype("f")
    fade = np.clip((radius - r) / (0.30 * radius), 0, 1)
    core = np.clip((r - 4) / 7, 0, 1)
    # Taper the halo correction where another bright star dominates.
    dominance = np.ones_like(r)
    near = sources[np.hypot(sources[:, 0] - x, sources[:, 1] - y) < radius + 445]
    for ox, oy, op in near:
        d = np.hypot(x - ox, y - oy)
        if d < 25 or d > radius + min(11 * np.sqrt(op), 445):
            continue
        relative = (
            np.hypot(xx + x - ox, yy + y - oy) / np.maximum(r, 1) * np.sqrt(power / op)
        )
        dominance = np.minimum(dominance, np.clip((relative - 0.65) / 0.75, 0, 1))
    active = fade * core * dominance
    # Smoothly attenuate the diffuse halo around very bright stars.
    envelope = 0.81 * np.exp(-2.8 * (r / radius) ** 2)
    floor = np.minimum(p, halo)
    narrow = floor + (p - floor) * (1 - 0.97 * support)
    # Only restore the compact excess, not the bright primary's underlying halo.
    neighbour = protect * np.maximum(p - cv.medianBlur(p, 5), 0)
    neighbour = 0.7 * neighbour + 0.3 * cv.GaussianBlur(neighbour, (0, 0), 1.1)
    new = p + active * (np.maximum(narrow * (1 - envelope), neighbour) - p)
    np.minimum(output[sy, sx], np.maximum(new, 0), out=output[sy, sx])
    spikes[sy, sx] += rays * fade * core
    return [float(x), float(y), radius, *map(float, strength)]


def export(basefile, ref, out):
    base = np.load(basefile, mmap_mode="r")
    adjusted = base.copy()
    found = candidates(base)
    catalog = []
    spikes = np.zeros_like(adjusted)
    for x, y, power in found:
        if min(x, y, base.shape[1] - x, base.shape[0] - y) < 32:
            continue
        row = transform(
            base, x, y, power, output=adjusted, spikes=spikes, sources=found
        )
        if row:
            catalog.append(row)
    adjusted += spikes
    del spikes
    print("PSF profiles", len(catalog), "of", len(found), flush=True)
    np.savetxt(
        out / "spikes.csv",
        catalog,
        fmt="%.5f",
        delimiter=",",
        header="x_zero_based,y_zero_based,radius_px,axis1,axis2,axis3",
    )
    h = fits.getheader(ref)
    if (h["NAXIS2"], h["NAXIS1"]) != base.shape:
        raise ValueError("WCS shape mismatch")
    h["BITPIX"] = -32
    h["BUNIT"] = "relative"
    h["HISTORY"] = "Display-only, nonlinear stellar luminance; not for photometry."
    h["HISTORY"] = "F115W 58%, F140M 32%, F210M 10%, original minus StarNet."
    h["HISTORY"] = "Bright-star diffraction profiles reshaped. See spikes.csv."
    if not np.array_equal(np.isfinite(base), np.isfinite(adjusted)):
        raise ValueError("Coverage changed")
    with fits.StreamingHDU(str(out / "N159_stars_L.fits"), h) as stream:
        for y in range(0, len(base), 256):
            stream.write(adjusted[y : y + 256] * 1e-6)
    preview(base, adjusted, catalog, out)


def preview(base, adjusted, catalog, out):
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(
        2, 2, figsize=(10, 10.6), layout="constrained", facecolor="#10131a"
    )
    for j, index in enumerate((0, 4)):
        x, y = map(round, catalog[index][:2])
        for i, a in enumerate((base, adjusted)):
            ax = axes[j, i]
            p = a[y - 248 : y + 248, x - 248 : x + 248]
            ax.imshow(
                np.arcsinh(p / 7),
                origin="lower",
                vmin=0,
                vmax=5,
                cmap="gray",
                interpolation="bilinear",
            )
            ax.set_axis_off()
            if j == 0:
                ax.set_title(
                    ["Original star blend", "Narrow spikes"][i],
                    color="white",
                    fontsize=15,
                )
    fig.suptitle(
        "N159    /    stellar luminance    /    same stretch",
        color="white",
        fontsize=17,
    )
    fig.savefig(out / "spikes_compare.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(4)
    args.out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=args.out) as temp:
        cache = Path(temp) / "blend.npy"
        combine(args.root / "Work", cache)
        export(cache, args.root / "05_Aligned/aligned_F115W.fits", args.out)
