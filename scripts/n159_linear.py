"""Export unstretched N159 FITS planes. Run from the JWST project venv."""

import argparse
import shutil
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import n159_color as nc
import n159_stars as ns
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

FULL = (nc.HEIGHT, nc.WIDTH)
HALF = (nc.NY, nc.NX)
REF = "14_N159_stars/N159_stars_L.fits"


def header(root, label, *notes, half=False):
    w = WCS(fits.getheader(root / REF))
    if half:
        w = w.slice((slice(None, None, 2),) * 2)
    h = w.to_header()
    h["OBJECT"] = "N159"
    h["BUNIT"] = "relative"
    h["LAYER"] = label
    h["STRETCH"] = "NONE"
    h["HISTORY"] = "N159 Proposal 5114. Linear scale, no display transfer. NaN invalid."
    for note in notes:
        h["HISTORY"] = note
    return h


def pairs(root, out):
    folder = out / "Bands"
    folder.mkdir(exist_ok=True)
    for i, band in enumerate(nc.NAMES, 1):
        short = band.split(";")[-1]
        files = [folder / f"{short}_{tag}.fits" for tag in ("Stars", "Starless")]
        if all(f.exists() for f in files):
            continue
        print("Separating", band, flush=True)
        src = f"R_{i:05}.fits"
        a, ha = fits.getdata(root / "Work" / src, header=True, memmap=False)
        b, hb = fits.getdata(
            root / "Work" / ("starless_" + src), header=True, memmap=False
        )
        assert (
            a.shape == b.shape == FULL
            and ha["FILENAME"] == hb["FILENAME"] == f"aligned_{band}.fits"
        )
        for y in range(0, len(a), 256):
            r = a[y : y + 256]
            s = b[y : y + 256]
            valid = (r != 0) & np.isfinite(r) & np.isfinite(s)
            s[~valid] = np.nan
            r -= s
        for dest, data, note in zip(
            files,
            (a, b),
            (
                "Signed R minus StarNet starless. No PSF reshaping or clipping.",
                "StarNet starless, with missing coverage restored to NaN.",
            ),
        ):
            h = header(
                root,
                dest.stem,
                note,
                "Siril Work sequence units. Before N159 background corrections.",
            )
            h["FILTER"] = band
            h["SOURCE"] = src
            tmp = dest.with_suffix(".part")
            fits.writeto(tmp, data, h, overwrite=True)
            tmp.replace(dest)
        del a, b, r, s, data


def luminance(root, cache, out):
    # Stage the six large inputs locally for the repeated overlapping reads.
    import tempfile

    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        work = Path(tmp)
        for i in range(1, 4):
            for prefix in ("", "starless_"):
                name = f"{prefix}R_{i:05}.fits"
                shutil.copyfile(root / "Work" / name, work / name)
        file = work / "before.npy"
        ns.combine(work, file)
        a = np.load(file, mmap_mode="r")
        h = header(
            root,
            "Stars_L_before",
            "Shortwave StarNet residuals after registration and zero floor.",
            "F115W 58%, F140M 32%, F210M 10%. Prior to reshaping.",
        )
        fits.writeto(out / "Stars_L_before.fits", a * 1e-6, h)
    shutil.copyfile(root / REF, out / "Stars_L_reshaped.fits")


def components(root, cache, out):
    folder = out / "Components"
    folder.mkdir(exist_ok=True)
    planes = np.load(cache / "maps.npy", mmap_mode="r").transpose(1, 0, 2)
    labels = [
        "Continuum_115",
        "Continuum_300",
        "Continuum_462",
        "Excess_212",
        "Excess_335",
        "Excess_470",
    ]
    for j, name in enumerate(labels):
        h = header(
            root,
            name,
            "2x2 bins. Weighted nonnegative fit. Peak-normalized basis.",
            "Before display-only blue offsets and local spike cleanup.",
            "Model coefficients only. No chemical identification.",
            half=True,
        )
        data = planes[j] * 1e-6
        if j in (3, 5):
            idx = {3: 4, 5: 8}[j]
            data[~np.isfinite(np.load(cache / f"b{idx}.npy", mmap_mode="r"))] = np.nan
        fits.writeto(folder / (name + ".fits"), data, h)
        print("Wrote", name, flush=True)


def mix(fields, mode):
    b, m, r, p, d = fields
    if mode == "A":
        return [1.08 * r + 0.18 * p, 0.72 * m + 0.21 * d, 0.97 * b + 0.24 * m]
    if mode == "B":
        return [
            1.10 * p + 0.41 * r + 0.05 * m,
            0.43 * p + 0.16 * r + 0.43 * m + 0.27 * b,
            0.85 * b + 0.29 * m + 0.04 * r,
        ]
    if mode == "C":
        return [
            0.80 * r + 0.85 * m + 0.08 * b,
            1.18 * p + 0.18 * r + 0.22 * m + 0.06 * b,
            1.12 * p + 0.09 * r + 0.34 * b,
        ]
    raise ValueError(mode)


def rgb_file(root, out, stack, name, description):
    h = header(
        root, name, "RGB planes. Relative working values, not photometry.", *description
    )
    h = fits.PrimaryHDU(data=np.zeros((3, 1, 1), "f"), header=h).header
    h["NAXIS1"] = nc.WIDTH
    h["NAXIS2"] = nc.HEIGHT
    buf = h.tostring().encode("ascii")
    f = stack.enter_context((out / (name + ".fits")).open("xb"))
    f.write(buf)
    n = len(buf) + 12 * nc.WIDTH * nc.HEIGHT
    f.truncate(n + (-n) % 2880)
    return f, len(buf)


def composites(root, cache, out):
    # Use the archived correction rather than re-estimating it.
    offset = fits.getdata(root / "15_N159_color/blue_display_offset.fits").astype("f")
    maps = np.load(cache / "maps.npy", mmap_mode="c").transpose(1, 0, 2)
    maps[0, :8080, :7472] -= cv.resize(offset, (7472, 8080))
    valid = np.isfinite(maps[0])
    for plane in maps:
        np.nan_to_num(plane, copy=False)
    catalog = np.loadtxt(root / "14_N159_stars/spikes.csv", delimiter=",")
    nc.clean(maps, 0, 0, catalog)
    stars = fits.getdata(root / REF, memmap=False)
    print("Loaded colour layers", flush=True)
    with ExitStack() as stack:
        handles = {}
        for key in ("A", "B", "C", "B_preStretch"):
            info = [
                "2x2 fitted sky upsampled. Blue offset and local spike repair.",
                "Mix on scaled fields, times 1e-5. See README.md for weights.",
            ]
            info.append(
                "With floors and faint blue gate. No tone curve."
                if key == "B_preStretch"
                else "Fixed mix before floors and faint blue gate. Signed values kept."
            )
            handles[key] = rgb_file(root, out, stack, "Nebula_" + key + "_RGB", info)
        handles["Stars"] = rgb_file(
            root,
            out,
            stack,
            "Stars_RGB",
            [
                "Native reshaped stellar L times a residual-based colour ratio.",
                "F115W/F210M tint. No asinh, highlight whitening or clipping.",
            ],
        )
        for y in range(0, nc.NY, 96):
            lo = max(0, y - 1)
            hi = min(nc.NY, y + 97)
            part = maps[:, lo:hi]
            sl = slice(2 * (y - lo), 2 * (y - lo + 96))

            def up(a, method=cv.INTER_LINEAR, sl=sl):
                return cv.resize(a, (2 * nc.NX, 2 * len(a)), interpolation=method)[sl]

            l = stars[2 * y : 2 * y + 192, : 2 * nc.NX].astype("f")
            ok = (up(valid[lo:hi].astype("B"), cv.INTER_NEAREST) > 0) & np.isfinite(l)

            def save(key, planes, ok=ok, y=y):
                f, start = handles[key]
                for j, a in enumerate(planes):
                    a[~ok] = np.nan
                    f.seek(start + 4 * (j * nc.HEIGHT + 2 * y) * nc.WIDTH)
                    f.write(
                        np.pad(a, ((0, 0), (0, 1)), constant_values=np.nan)
                        .astype(">f4")
                        .tobytes()
                    )

            tint = up(part[6])
            save("Stars", (l * (1 + factor * tint) for factor in (0.36, -0.03, -0.39)))
            fields = [
                part[k] / s for k, s in zip([0, 1, 2, 4, 7], [12, 15, 34, 40, 60])
            ]
            for key in "ABC":
                save(key, (up(a * 1e-5) for a in mix(fields, key)))
            _, prepared = nc.diffuse(part)
            save("B_preStretch", (up(a * 1e-5) for a in mix(prepared, "B")))
            if y % 960 == 0:
                print("RGB row", 2 * y, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--stage",
        choices=["all", "prepare", "pairs", "luminance", "components", "composites"],
        default="all",
    )
    args = parser.parse_args()
    root, cache, out = args.root, args.cache, args.out
    cv.setNumThreads(5)
    cache.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    if args.stage in ("prepare", "all"):
        for index in range(1, 10):
            nc.prepare(root, cache, index, root / "Work")
        nc.layers(root, cache)
    if args.stage in ("pairs", "all"):
        pairs(root, out)
    for stage in (luminance, components, composites):
        if args.stage in (stage.__name__, "all"):
            stage(root, cache, out)
