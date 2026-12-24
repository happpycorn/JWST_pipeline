"""Resample the flat MIRI mosaics onto the tilted wallpaper frame.

Every band gets one interpolation at its own resolution. A single translation,
measured from Gaia stars, ties it to the HST F555W mosaic on the same frame.
"""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

from scripts.ic2163_grid import BANDS, align, catalog, listed, read, stars

MIRI = BANDS[4:]


def resample(a, w, ref, shape, shift):
    """Cubic interpolation of signed data. Gaps stay NaN and are never filled."""
    ok = np.isfinite(a)
    near = cv2.blur(ok.astype("f4"), (5, 5))
    mean = cv2.blur(np.where(ok, a, 0).astype("f4"), (5, 5)) / np.maximum(near, 1e-6)
    solid = np.where(ok, a, mean).astype("f4")
    out = np.empty(shape, "f4")
    for j in range(0, shape[0], 256):
        y, x = np.mgrid[j : min(j + 256, shape[0]), 0 : shape[1]]
        sky = ref.pixel_to_world_values(x + shift[0], y + shift[1])
        u, v = (q.astype("f4") for q in w.world_to_pixel_values(*sky))
        z = cv2.remap(solid, u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
        m = cv2.remap(
            ok.astype("f4"), u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )
        out[j : j + 256] = np.where(m > 0.999, z, np.nan)
    return out


def main(root, hst, dest, flat):
    cv2.setNumThreads(2)
    dest.mkdir(parents=True, exist_ok=False)
    base, ref, _ = read(hst / "F555W.fits")
    cat = catalog(root)
    records = {"F555W": stars(base, ref, cat, ref)}
    sums = listed(root / flat / "SHA256SUMS")
    data, info = {}, {}
    for b in MIRI:
        path = root / flat / f"{b}_flat.fits"
        with path.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        assert sha == sums[path.name]
        a, w, unit = read(path)
        assert unit == "MJy/sr"
        data[b] = a, w
        records[b] = stars(a, w, cat, ref)
        info[b] = {"file": str(path), "sha256": sha}
    after = {}
    for b in MIRI:
        shift = align(records, b)
        out = resample(*data.pop(b), ref, base.shape, shift)
        after[b] = stars(out, ref, cat, ref)
        head = ref.to_header()
        head["BUNIT"], head["FILTER"], head["BGTYPE"] = "MJy/sr", b, "DETPAT"
        fits.HDUList(
            [
                fits.PrimaryHDU(out, head),
                fits.ImageHDU(np.isfinite(out).astype("uint8"), name="FOOTPRINT"),
            ]
        ).writeto(dest / f"{b}.fits", checksum=True)
        other = records["F555W"] if b == "F770W" else after["F770W"]
        same = sorted(set(after[b]) & set(other))
        d = np.array([np.subtract(after[b][i], other[i])[:2] for i in same]) * 0.05
        info[b].update(
            shift_px=shift.tolist(),
            tied_to="F555W" if b == "F770W" else "F770W",
            stars=len(same),
            residual_arcsec=np.median(d, 0).tolist(),
            scatter_arcsec=float(np.median(np.hypot(*(d - np.median(d, 0)).T))),
            fwhm_before=float(np.median([s[2] for s in records[b].values()])),
            fwhm_after=float(np.median([s[2] for s in after[b].values()])),
            coverage=float(np.isfinite(out).mean()),
        )
        print(b, json.dumps(info[b]), flush=True)
    (dest / "wide.json").write_text(json.dumps(info, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("hst", type=Path, help="Folder with the wallpaper HST mosaics")
    parser.add_argument("dest", type=Path)
    parser.add_argument("--flat", default="05_miri_flat_v5")
    main(**vars(parser.parse_args()))
