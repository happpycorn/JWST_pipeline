"""IC 2163 V4. Fit only a sky plane, validate in spatial blocks, preserve the native grid."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from scripts.ic2163_background import (
    blank,
    cells,
    direction,
    fit_plane,
    load,
    mapping,
    plane,
    plane_stats,
    remap,
    span,
)
from scripts.ic2163_miri_check import BANDS, POINTS, source


def cross_validate(t):
    x, y, _, z = t.T
    fold = ((x // 192 + 2 * (y // 192)) % 5).astype(int)
    residual = np.empty_like(z)
    for i in range(5):
        test = fold == i
        train = t[~test]
        if not test.any() or len(np.unique(np.sign(train[:, 2]))) != 2:
            raise ValueError("Check coverage of both outer sky regions")
        residual[test] = z[test] - plane(fit_plane(train), x[test], y[test])
    return fold, residual


def subtract_native(path, out, p, ref):
    with fits.open(path) as h:
        hdr = h[0].header.copy()
        z = h[0].data.astype("f4")
        footprint = h["FOOTPRINT"].data.copy()
        assert hdr["COLTRIAL"] and hdr["BUNIT"] == "MJy/sr"
        np.testing.assert_equal(footprint, np.isfinite(z))
    native = WCS(hdr)
    x, y = mapping(native, ref, *[slice(0, n) for n in z.shape])
    model = plane(p, x, y).astype("f4")
    model[footprint == 0] = np.nan
    flat = z - model
    hdr["BGTYPE"] = "PLANE"
    hdr["BGZERO"] = ("RELATIVE", "Outer sky referenced, signed MJy/sr")
    hdr.add_history("V3 minus robust outer-sky plane including constant. See BG_MODEL.")
    hdr.add_history("Fit grid, samples and coefficients in accompanying QA directory.")
    wcs = native.to_header()
    wh = wcs.copy()
    wh["BUNIT"] = hdr["BUNIT"]
    wcs["MASKTYPE"] = "OBSERVED"
    fits.HDUList(
        [
            fits.PrimaryHDU(flat, hdr),
            fits.ImageHDU(model, wh, name="BG_MODEL"),
            fits.ImageHDU(footprint, wcs, name="FOOTPRINT"),
        ]
    ).writeto(out, checksum=True)
    with fits.open(out) as h:
        assert all(e.verify_checksum() == 1 and e.verify_datasum() == 1 for e in h)
        np.testing.assert_equal(np.isfinite(h[0].data), footprint)
        np.testing.assert_equal(h["FOOTPRINT"].data, footprint)
        np.testing.assert_allclose(
            h[0].data + h["BG_MODEL"].data, z, rtol=2e-7, atol=1e-6
        )
    return flat, native


def contrast(z, x, y, r):
    patch = z[y - 48 : y + 49, x - 48 : x + 49]
    d = np.hypot(*np.ogrid[-48:49, -48:49])
    core = patch[d <= r]
    ring = patch[(d >= r + 11) & (d <= r + 23)]
    return float(np.nanmedian(core) - np.nanmedian(ring))


def run(root, grid, src, dest):
    dest.mkdir()
    qa = dest / "QA"
    qa.mkdir()
    base, side = blank(root, grid)
    mask = base & (abs(side) > 85)
    np.testing.assert_equal(mask, np.load(grid / "mask.npy"))
    ref = WCS(fits.getheader(grid / "wcs.fits"), naxis=2)
    fits.writeto(
        qa / "sky_mask.fits", mask.astype("u1"), ref.to_header(), checksum=True
    )
    old = WCS(fits.getheader(source(root, BANDS[0], "v1")))
    spots = {
        "IC_arm": (840, 1740, 9),
        "NGC_arm": (2280, 1320, 9),
        "faint_arm": (2070, 1480, 9),
    }
    for key in ("A", "B"):
        x, y = ref.world_to_pixel_values(*old.pixel_to_world_values(*POINTS[key]))
        spots[key] = (round(float(x)), round(float(y)), 22)
    metrics = {"spots_xy_radius": spots, "bands": {}}
    for b in BANDS:
        z = load(grid, b, "trial")
        t = cells(z, mask, side)
        fold, res = cross_validate(t)
        p = fit_plane(t)
        flat, w = subtract_native(
            src / f"{b}_columns.fits", dest / f"{b}_flat.fits", p, ref
        )
        coords = mapping(ref, w, *[slice(0, n) for n in mask.shape])
        np.testing.assert_equal(
            z, remap(fits.getdata(src / f"{b}_columns.fits").astype("f4"), coords)
        )
        v = remap(flat, coords)
        after = cells(v, mask, side)
        np.testing.assert_equal(t[:, :3], after[:, :3])
        np.savetxt(
            qa / f"{b}_sky.csv",
            np.column_stack([t, fold, res, after[:, 3]]),
            delimiter=",",
            header="x,y,HST_y_arcsec,V3,fold,held_out_residual,V4",
            comments="",
        )
        rec = {
            "v3": plane_stats(t),
            "v4": plane_stats(after),
            "plane_sx_sy_per_1k_level_at_1500_1050": p.tolist(),
            "cv_p95_p05": span(res),
            "sensitivity": {
                str(c): fit_plane(cells(z, base & (abs(side) > c), side)).tolist()
                for c in [75, 95]
            },
            "stripes": direction(v, mask)[0],
            "contrast_v3_v4": {
                k: [contrast(a, *pt) for a in (z, v)] for k, pt in spots.items()
            },
            "negative_pixels": int((flat < 0).sum()),
            "observed": int(np.isfinite(flat).sum()),
        }
        metrics["bands"][b] = rec
        print(b, rec, flush=True)
    (qa / "measurements.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    cv2.setNumThreads(2)
    run(*map(Path, sys.argv[1:]))
