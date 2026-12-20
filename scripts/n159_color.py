"""N159 display composites, from the existing fixed basis and corrected star layer.

Work in micro-units of the Siril sequence. Sample nebular colours on 2x2 bins,
keep the stellar luminance at native resolution. These are display maps only.
"""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

NAMES = (
    "F115W",
    "F140M",
    "F210M",
    "F212N",
    "F300M",
    "F335M",
    "F360M",
    "F444W;F470N",
    "F460M",
)
HEIGHT, WIDTH = 16170, 14957
NY, NX = HEIGHT // 2, WIDTH // 2
# Stellar centroid differences from F115W, in native pixels. These are display
# registration offsets for this sequence, not corrections to the source WCS.
SHIFT = [
    (0, 0),
    (0, 0),
    (0.18, 0.12),
    (0, 0),
    (0.05, -1.09),
    (0.09, -1.07),
    (0.10, -1.03),
    (0, 0),
    (0.18, -0.80),
]


def offset_on_grid(root, label):
    corr, ch = fits.getdata(
        root / "13_N159_relative" / f"{label}_offset.fits", header=True
    )
    w = WCS(fits.getheader(root / "05_Aligned" / "aligned_F115W.fits"))
    y, x = np.mgrid[:NY:9j, :NX:9j]
    u, v = WCS(ch).world_to_pixel_values(
        *w.pixel_to_world_values(2 * x + 0.5, 2 * y + 0.5)
    )
    pts = np.column_stack([x.ravel(), y.ravel()])
    mapped = np.column_stack([u.ravel(), v.ravel()])
    matrix, _ = cv.findHomography(pts, mapped)
    if np.max(abs(cv.perspectiveTransform(pts[None], matrix)[0] - mapped)) > 0.001:
        raise ValueError("Unexpected distortion")
    return cv.warpPerspective(
        corr.astype("f") * (1e6 / 65535),
        matrix,
        (NX, NY),
        flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
        borderMode=cv.BORDER_REPLICATE,
    )


def prepare(root, cache, index, work):
    band = NAMES[index - 1]
    file = f"R_{index:05}.fits"
    a, h = fits.getdata(work / file, header=True, memmap=False)
    b, hb = fits.getdata(work / ("starless_" + file), header=True, memmap=False)
    if not (
        a.shape == b.shape == (HEIGHT, WIDTH)
        and h["FILENAME"] == hb["FILENAME"] == f"aligned_{band}.fits"
    ):
        raise ValueError(f"Wrong inputs for {band}")
    offset = (
        offset_on_grid(root, {4: "F212N", 8: "F470N"}[index])
        if index in (4, 8)
        else None
    )
    image = np.lib.format.open_memmap(
        cache / f"b{index}.npy", "w+", dtype="f", shape=(NY, NX)
    )
    if index in (1, 3):
        star = np.lib.format.open_memmap(
            cache / f"s{index}.npy", "w+", dtype="f", shape=(NY, NX)
        )
    for y in range(0, NY, 128):
        sl = np.s_[2 * y : 2 * (y + 128), : NX * 2]
        raw = a[sl].astype("f")
        blank = b[sl].astype("f")
        good = (raw != 0) & np.isfinite(raw) & np.isfinite(blank)
        if index == 4:
            good &= (blank > 0) & (raw > 0)

        def bin2(t):
            return cv.resize(t, (NX, len(t) // 2), interpolation=cv.INTER_AREA)

        weight = bin2(good.astype("f"))
        z = bin2(np.where(good, blank * 1e6, 0)) / np.maximum(weight, 0.25)
        if offset is not None:
            z -= offset[y : y + 128]
        image[y : y + 128] = np.where(weight >= 0.5, z, np.nan)
        if index in (1, 3):
            star[y : y + 128] = bin2(
                np.where(good, np.maximum(raw - blank, 0) * 1e6, 0)
            )
    print(
        "Binned",
        band,
        np.nanpercentile(image[::5, ::5], [1, 5, 20, 50, 80, 95, 99, 99.9]),
        flush=True,
    )


def basis(root):
    with np.load(root / "06_NMF_fixed/model_basis.npz") as fit:
        if tuple(fit["bands"]) != tuple(n.split(";")[-1] for n in NAMES):
            raise ValueError("Unexpected filter order")
        # Express coefficients in anchor-band units. This change of variables
        # leaves the nonnegative weighted least squares objective unchanged.
        return (
            (fit["W"] / fit["W"].max(axis=0)).astype("f"),
            (fit["sigma"] * 1e6).astype("f"),
            float(fit["rel_floor"]),
        )


def project(v, model):
    """Cyclic coordinate descent on the sparse weighted normal equations."""
    w, sigma, floor = model
    m = np.isfinite(v)
    z = np.where(m, v, 0)
    weights = m / (sigma[:, None] ** 2 + (floor * z) ** 2)
    cross = []
    rhs = []
    for j in range(6):
        idx = np.flatnonzero(w[:, j])
        wm = weights[idx] * w[idx, j, None]
        norm = np.maximum((wm * w[idx, j, None]).sum(0), 1.0e-16)
        rhs.append((wm * z[idx]).sum(0) / norm)
        cross.append(
            [
                (k, (wm * w[idx, k, None]).sum(0) / norm)
                for k in range(6)
                if k != j and w[idx, k].any()
            ]
        )
    h = np.zeros((6, v.shape[1]), "f")
    h[:3] = np.maximum(z[[0, 4, 8]], 0)
    original = h
    cols = np.arange(h.shape[1])
    for it in range(160):
        check = (it + 1) % 12 == 0 or it == 159
        if check:
            prev = h.copy()
        for j in (3, 4, 5, 0, 2, 1):
            q = rhs[j].copy()
            for k, c in cross[j]:
                q -= c * h[k]
            np.maximum(q, 0, out=h[j])
        if check:
            original[:, cols] = h
            keep = np.any(abs(prev - h) > 0.00001 * (1 + h), axis=0)
            if not keep.any():
                break
            cols = cols[keep]
            h = h[:, keep]
            rhs = [q[keep] for q in rhs]
            cross = [[(k, c[keep]) for k, c in row] for row in cross]
    return original


def blur(a, sigma):
    return cv.GaussianBlur(a, (0, 0), sigma)


def layers(root, cache):
    model = basis(root)
    bands = [np.load(cache / f"b{i}.npy", mmap_mode="r") for i in range(1, 10)]
    stars = [np.load(cache / f"s{i}.npy", mmap_mode="r") for i in (1, 3)]
    out = np.lib.format.open_memmap(
        cache / "maps.npy", "w+", dtype="f", shape=(NY, 8, NX)
    )
    for y in range(0, NY, 96):
        lo = max(0, y - 12)
        hi = min(y + 108, NY)
        take = np.s_[y - lo : y - lo + 96]
        block = []
        for data, (dx, dy) in zip(bands, SHIFT):
            t = data[lo:hi]
            if dx or dy:
                t = cv.warpAffine(
                    t,
                    np.float32([[1, 0, -dx / 2], [0, 1, -dy / 2]]),
                    (NX, len(t)),
                    flags=cv.INTER_LINEAR,
                    borderMode=cv.BORDER_REPLICATE,
                )
            block.append(t[take])
        v = np.stack(block)
        ok = np.all(np.isfinite(v[[0, 1, 2, 4, 5, 6, 8]]), axis=0)
        result = np.full((8, *ok.shape), np.nan, "f")
        if ok.any():
            result[:6, ok] = project(v[:, ok], model)
            # A colour index from flux in the original pre-reshape stellar
            # residuals. The finished stellar luminance is added exactly once.
            a, b = [blur(s[lo:hi], 1.45)[take] for s in stars]
            result[6] = np.clip((b - 0.91 * a) / (b + 0.91 * a + 3) * 2.1, -1, 1)
            result[7] = v[5]
        out[y : y + 96] = result.transpose(1, 0, 2)
    out.flush()
    print("Full projection complete", flush=True)


def tone(raw):
    """Common brightness transfer, with a slow shoulder for the bright knots."""
    v = np.arcsinh(np.maximum(raw, 0) * 1.8) * 0.247
    return np.minimum(v, 0.69) + 0.275 * (-np.expm1(-np.maximum(v - 0.69, 0) / 0.275))


def diffuse(maps):
    b, m, r, _h, p, _t, _idx, f = maps
    # Use more of the reliable 3.35 micron emission where shortwave
    # backgrounds have strong detector structure at low surface brightness.
    m = np.maximum((m - 3.4) / 15, 0)
    r = np.maximum((r - 5.5) / 34, 0)
    p = np.maximum((p - 1.0) / 40, 0)
    dust = np.maximum((f - 4.4) / 60, 0)
    b = np.maximum((b - 4.6) / 12, 0)
    gate = 0.48 + 0.52 * np.clip((dust * 0.72 + m * 0.28) * 2, 0, 1)
    b = b * gate + 0.3 * m * (1 - gate)
    energy = 0.16 * b + 0.18 * m + 0.12 * r + 0.17 * p + 0.37 * dust
    light = 0.034 + 0.96 * tone(energy * 1.25)
    light = np.clip(
        light + 0.32 * (light - blur(light, 1.65)) + 0.34 * (light - blur(light, 10)),
        0.023,
        0.97,
    )
    return light, (b, m, r, p, dust)


def colour(light, fields, mode):
    b, m, r, p, d = fields
    if mode == "A":
        rgb = [1.08 * r + 0.18 * p, 0.72 * m + 0.21 * d, 0.97 * b + 0.24 * m]
    elif mode == "B":
        rgb = [
            1.10 * p + 0.41 * r + 0.05 * m,
            0.43 * p + 0.16 * r + 0.43 * m + 0.27 * b,
            0.85 * b + 0.29 * m + 0.04 * r,
        ]
    elif mode == "C":
        rgb = [
            0.80 * r + 0.85 * m + 0.08 * b,
            1.18 * p + 0.18 * r + 0.22 * m + 0.06 * b,
            1.12 * p + 0.09 * r + 0.34 * b,
        ]
    rr, gg, bb = [x + y for x, y in zip(rgb, (0.087, 0.10, 0.133))]
    mean = 0.28 * rr + 0.53 * gg + 0.19 * bb
    ch = [(x - mean) / mean for x in (rr, gg, bb)]
    sat = np.minimum(
        1.04,
        np.minimum(
            0.87 / np.maximum(-np.minimum.reduce(ch), 0.01),
            (1 - light) / np.maximum(light * np.maximum.reduce(ch), 0.001),
        ),
    )
    return np.stack([light * (1 + sat * x) for x in ch], axis=-1)


def add_stars(rgb, star, tint):
    k = tint * (1 - star**2)
    for i, factor in enumerate((0.36, -0.03, -0.39)):
        rgb[:, :, i] += (1 - rgb[:, :, i]) * np.minimum(star * (1 + factor * k), 1)
    return rgb


def write_planes(handle, pixels, y, offset):
    for j in range(3):
        handle.seek(offset + 4 * (j * HEIGHT + y) * WIDTH)
        handle.write(pixels[:, :, j].astype(">f4").tobytes())


def rgb_header(source, mode):
    h = source.copy()
    h.remove("HISTORY", remove_all=True, ignore_missing=True)
    h["NAXIS"] = 3
    h.set("NAXIS3", 3, after="NAXIS2")
    h["BUNIT"] = "display [0,1]"
    h["OBJECT"] = "N159"
    h["PALETTE"] = mode
    h["HISTORY"] = "N159 fixed-basis false colour, 2x2 diffuse bins, native star layer."
    h["HISTORY"] = "Display transfer already applied. RGB plane order. No photometry."
    return h.tostring().encode("ascii")


def clean(maps, y0, x0, cat):
    """Suppress residual StarNet diffraction in the diffuse display only."""
    _, ny, nx = maps.shape
    for cx, cy, radius, *_ in cat:
        if radius < 140:
            continue
        x = (cx - 0.5) / 2 - x0
        y = (cy - 0.5) / 2 - y0
        reach = radius * 0.55
        margin = int(reach) + 48
        if x + margin < 0 or x - margin >= nx or y + margin < 0 or y - margin >= ny:
            continue
        j, i = max(0, int(y) - margin), max(0, int(x) - margin)
        box = maps[:, j : int(y) + margin, i : int(x) + margin]
        yy, xx = np.indices(box[0].shape, dtype="f")
        yy -= y - j
        xx -= x - i
        r = np.hypot(yy, xx)
        cross = np.full_like(r, 1e4)
        for t in np.deg2rad([5.15, 65.15, 125.15, 155.15]):
            np.minimum(
                cross,
                abs(yy * np.float32(np.cos(t)) - xx * np.float32(np.sin(t))),
                out=cross,
            )
        arm = np.clip((6 + radius * 0.019 + 0.016 * r - cross) / 8, 0, 1)
        centre = np.clip((radius * 0.21 - r) / (0.105 * radius), 0, 1)
        mask = np.maximum(centre, arm) * np.clip((reach - r) / (0.24 * radius), 0, 1)
        if mask.max() == 0:
            continue
        # Normalized local averages at three scales. Widen the support only
        # where there are too few usable surrounding pixels near the core.
        weight = (1 - mask) ** 3 * (box[7] > 0)

        def smooth(z, n):
            return cv.boxFilter(cv.boxFilter(z, -1, (n, n)), -1, (n, n))

        def interpolate(a, w, n):
            den = smooth(w, n)
            return smooth(a * w, n) / np.maximum(den, 0.0001), np.clip(den / 0.11, 0, 1)

        n = max(51, int(radius * 0.31) | 1)
        for k in (0, 1, 2, 4, 7):
            q = box[k]
            wide, u = interpolate(q, weight, n)
            mid, v = interpolate(q, weight, 41)
            small, w = interpolate(q, weight, 19)
            ref = wide + v * (mid - wide)
            ref += w * (small - ref)
            q += mask * np.maximum.reduce((u, v, w)) * (ref - q)
        box[6] *= 1 - 0.89 * mask


def blue_offset(root, cache):
    from n159_seams import design, footprints, robust_solve
    from scipy import sparse

    a = np.load(cache / "maps.npy", mmap_mode="r")

    # Preserve alignment of bin centres between the diagnostic and native grid.
    def sample(k):
        plane = a[:8080, k, :7472]
        half = cv.resize(plane, (1868, 2020), interpolation=cv.INTER_AREA)
        return cv.resize(half, (934, 1010), interpolation=cv.INTER_AREA)

    b, m, f = map(sample, (0, 1, 7))
    w = WCS(fits.getheader(root / "05_Aligned/aligned_F115W.fits")).slice(
        (slice(None, None, 16),) * 2
    )
    poly = footprints(root / "F140M/04_stage3", w, b.shape)
    mat, count = design({"poly": poly, "m": b})
    _y, x = np.indices(b.shape)
    good = (
        np.isfinite(b + f) & (count > 0.5) & (f < 20) & (m < 9) & (b > 0) & (x % 3 != 0)
    )
    z = b[good]
    slope = f[good] - np.median(f[good])
    X = sparse.hstack([mat[good.ravel()], slope[:, None]], format="csr")
    coef = robust_solve(
        X,
        z - np.median(z),
        np.ones_like(z),
        np.r_[np.full(mat.shape[1], 50.0), 500.0],
        0.72,
    )
    q = (mat @ coef[:-1]).reshape(f.shape)
    q -= np.median(q[good])
    return q.astype("f"), w


def clean_grid(root, cache, out):
    correction, w = blue_offset(root, cache)
    header = w.to_header()
    header["BUNIT"] = "1e-6 Siril units"
    header["HISTORY"] = (
        "Display offset for fitted blue continuum only. Not a flux calibration."
    )
    fits.writeto(out / "blue_display_offset.fits", correction, header)
    maps = np.load(cache / "maps.npy", mmap_mode="c").transpose(1, 0, 2)
    maps[0, :8080, :7472] -= cv.resize(correction, (7472, 8080))
    valid = np.isfinite(maps[0])
    for a in maps:
        np.nan_to_num(a, copy=False)
    cat = np.loadtxt(root / "14_N159_stars/spikes.csv", delimiter=",")
    clean(maps, 0, 0, cat)
    maps[0, ~valid] = np.nan
    return maps


def render(root, cache, out):
    from contextlib import ExitStack

    maps = clean_grid(root, cache, out)
    print("Corrected sky and stellar residuals", flush=True)
    star, h = fits.getdata(
        root / "14_N159_stars/N159_stars_L.fits", header=True, memmap=False
    )
    header = rgb_header(h, "B")
    # Store 16-bit RGB scratch rasters, with a rotated print crop made separately.
    with ExitStack() as stack:
        rgbfits = stack.enter_context((out / "N159_B_RGB.fits").open("xb"))
        rgbfits.write(header)
        n = len(header) + HEIGHT * WIDTH * 12
        rgbfits.truncate(n + (-n) % 2880)
        arrays = {
            k: np.memmap(
                cache / (k + ".dat"),
                dtype=np.uint16,
                mode="w+",
                shape=(HEIGHT, WIDTH, 3),
            )
            for k in "ABC"
        }
        for y in range(0, NY, 128):
            lo, hi = max(0, y - 48), min(y + 176, NY)
            m = np.nan_to_num(maps[:, lo:hi])
            ok = np.isfinite(maps[0, lo:hi])
            light, fields = diffuse(m)

            def up(data, method=cv.INTER_LINEAR, start=2 * (y - lo)):
                part = cv.resize(data, (NX * 2, len(data) * 2), interpolation=method)
                return part[start : start + 256]

            l = star[y * 2 : y * 2 + 256, : NX * 2].astype("f")
            mask = (up(ok.astype("B"), cv.INTER_NEAREST) == 1) & np.isfinite(l)
            stellar = np.clip(np.arcsinh(np.nan_to_num(l) * 1e6 / 16) / 5, 0, 1)
            tint = up(m[6])
            for mode in "ABC":
                sky = colour(light, fields, mode)
                rgb = add_stars(up(sky), stellar, tint)
                np.clip(rgb, 0, 1, out=rgb)
                rgb[~mask] = 0
                arrays[mode][2 * y : 2 * y + 256, : NX * 2] = np.uint16(
                    rgb * 65535 + 0.5
                )
                if mode == "B":
                    rgb[~mask] = np.nan
                    write_planes(
                        rgbfits,
                        np.pad(rgb, ((0, 0), (0, 1), (0, 0)), constant_values=np.nan),
                        2 * y,
                        len(header),
                    )
            if y % 1024 == 0:
                print("RGB row", 2 * y, flush=True)
        for array in arrays.values():
            array.flush()


def prints(cache, out, mode):
    """A filled rectangular crop like the existing V2 composition, north at left of vertical."""
    import tifffile
    from PIL import Image, ImageCms

    a = np.memmap(
        cache / (mode + ".dat"), dtype="uint16", mode="r", shape=(HEIGHT, WIDTH, 3)
    )
    w, h = 10400, 11616
    trans = cv.getRotationMatrix2D(((WIDTH - 1) / 2, (HEIGHT - 1) / 2), -24, 1.0)
    trans[:, 2] += np.array([(w - WIDTH) / 2, (h - HEIGHT) / 2])
    trans[1] *= -1
    trans[1, -1] += h - 1
    sky = cv.warpAffine(a, trans, (w, h), flags=cv.INTER_CUBIC)
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    name = f"N159_{mode}"
    tifffile.imwrite(
        out / (name + ".tif"),
        sky,
        photometric="rgb",
        metadata=None,
        description="N159 / JWST NIRCam / display colour " + mode,
        iccprofile=icc,
    )

    # Downsample in approximate linear light for the bright stars.
    def down(z):
        parts = []
        for y in range(0, len(z), 256):
            t = (z[y : y + 256].astype("f") / 65535) ** 1.9
            parts.append(
                cv.resize(t, (w // 4, len(t) // 4), interpolation=cv.INTER_AREA)
            )
        return np.uint8(255 * np.vstack(parts) ** (1 / 1.9) + 0.5)

    small = down(sky)
    Image.fromarray(small).save(
        out / (name + ".jpg"), quality=96, subsampling=0, icc_profile=icc
    )
    print(
        mode,
        "empty pixels",
        np.sum(sky.max(2) == 0),
        "RGB percentiles",
        np.percentile(small, [1, 25, 50, 75, 99, 99.99], axis=(0, 1)),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "cache", type=Path, help="Scratch folder on disk with at least 12 GB free"
    )
    args = parser.parse_args()
    cv.setNumThreads(5)
    args.out.mkdir(parents=True)
    args.cache.mkdir(parents=True)
    for i in range(1, 10):
        prepare(args.root, args.cache, i, args.root / "Work")
    layers(args.root, args.cache)
    render(args.root, args.cache, args.out)
    for mode in "BAC":
        prints(args.cache, args.out, mode)
