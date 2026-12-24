"""Controlled MIRI trial on v2 WCS. Transfer only the detector-column correction."""

import json
import sys
import warnings
from functools import partial
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.stats import mad_std, sigma_clip
from astropy.wcs import WCS
from scipy.ndimage import distance_transform_edt, map_coordinates
from stdatamodels.jwst import datamodels

from core.miri_selfblur import MIRI_SIGMA, miri_offsets
from scripts.ic2163_background import cutout, mapping
from scripts.ic2163_miri_check import BANDS, source


def estimate(root, b, cache=None):
    rows = {}
    for path in sorted(source(root, b, "v2").parent.glob("*_tweakreg.fits")):
        a, _ = read(path, cache)
        delta, score = miri_offsets(a, ~np.isfinite(a))
        rows[path.name] = (score, delta.tolist())
    return rows


def read(path, cache):
    with fits.open(cache / path.name if cache else path) as h:
        image = h[0] if cache else h["SCI"]
        a = image.data.astype("f4")
        if cache is None:
            a[h["DQ"].data != 0] = np.nan
        return a, WCS(image.header)


def transfer(root, b, out, cache=None):
    p = source(root, b, "v2")
    v2, hdr = fits.getdata(p, header=True)
    ref = WCS(hdr)
    offsets = json.loads(next(p.parent.glob("_bg_offsets_cache*.json")).read_text())[
        "offsets"
    ]
    profiles = cache / f"{b}_offsets.json" if cache else None
    table = json.loads(profiles.read_text()) if profiles else estimate(root, b)
    assert sorted(table) == sorted(offsets) and len(table) == 48
    (out / f"{b}_offsets.json").write_text(json.dumps(table))
    patches = []
    for i, (name, level) in enumerate(sorted(offsets.items())):
        a, w = read(p.parent / name, cache)
        col = np.asarray(table[name][1], dtype="f4")
        a -= level
        weights = np.minimum(
            distance_transform_edt(np.isfinite(a) & (a != 0)) / 15, 1
        ).astype("f4")
        sl = cutout(w, ref, v2.shape)
        with datamodels.open(str(p.parent / name)) as model:
            inverse = partial(model.meta.wcs.invert, with_bounding_box=False)
            u, v = mapping(ref, w, *sl, inverse=inverse)
        coords = np.array([v, u])
        z = map_coordinates(a, coords, order=1, cval=np.nan)
        weight = map_coordinates(weights, coords, order=1, cval=0.0)
        off = map_coordinates(col, [u], order=1, cval=0.0)
        patches.append((*sl, z, weight, off))
        if (i + 1) % 12 == 0:
            print(b, i + 1, "projected", flush=True)
    # Same 3-MAD rejection on unmodified data as v2. Compare a replay to v2
    # and never replace the actual v2 image with the approximate replay.
    delta = np.zeros(v2.shape, "f4")
    error = np.full(v2.shape, np.nan, "f4")
    for i in range(0, len(v2), 80):
        j = min(len(v2), i + 80)
        active = [p for p in patches if p[0].start < j and p[0].stop > i]
        if not active:
            continue
        z = np.full((len(active), j - i, v2.shape[1]), np.nan, "f4")
        ww = np.zeros_like(z)
        dc = np.zeros_like(z)
        for k, (y, x, img, weight, off) in enumerate(active):
            lo, hi = max(i, y.start), min(j, y.stop)
            q = slice(lo - y.start, hi - y.start)
            dst = k, slice(lo - i, hi - i), x
            z[dst] = img[q]
            ww[dst] = weight[q]
            dc[dst] = off[q]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            good = ~sigma_clip(z, sigma=3, maxiters=3, axis=0, stdfunc=mad_std).mask
        ww[~good] = 0
        total = ww.sum(0)
        ok = total > 0
        error[i:j][ok] = np.nansum(z * ww, axis=0)[ok] / total[ok] - v2[i:j][ok]
        delta[i:j][ok] = (dc * ww).sum(0)[ok] / total[ok]
    print(
        b,
        "replay (p50,95,99,99.9)",
        np.nanpercentile(abs(error), [50, 95, 99, 99.9]),
        "unsupported",
        int((np.isfinite(v2) & ~np.isfinite(error)).sum()),
        flush=True,
    )
    support = np.isfinite(error)
    delta[~support] = 0
    assert np.nanpercentile(abs(error), 95) < 0.001
    result = v2 - delta
    assert np.array_equal(np.isfinite(result), np.isfinite(v2))
    hdr["BUNIT"] = "MJy/sr"
    hdr["COLTRIAL"] = True
    hdr["COLSIG"] = MIRI_SIGMA
    hdr.add_history(
        "V2 minus projected MIRI column offsets. V2 background levels retained."
    )
    hdr.add_history(
        "GWCS replay of DQ mask, feather weights and V2 clipping. See REPLAY."
    )
    fits.HDUList(
        [
            fits.PrimaryHDU(result, hdr),
            fits.ImageHDU(
                np.where(np.isfinite(v2), delta, np.nan), hdr, name="CORRECTION"
            ),
            fits.ImageHDU(error, hdr, name="REPLAY"),
            fits.ImageHDU(
                np.isfinite(v2).astype("u1"), ref.to_header(), name="FOOTPRINT"
            ),
        ]
    ).writeto(out / f"{b}_columns.fits", checksum=True)


if __name__ == "__main__":
    root, dest = map(Path, sys.argv[1:3])
    dest.mkdir()
    for band in BANDS:
        transfer(root, band, dest, Path(sys.argv[3]) if len(sys.argv) > 3 else None)
