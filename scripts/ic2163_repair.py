"""Repair the IC 2163 trial's display copies at native sampling before mixing."""

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import binary_fill_holes, find_objects, label

from core.alignment import _fix_nans_and_edges
from scripts.ic2163_grid import BANDS, blur, read
from scripts.ic2163_unmix import project


def holes(a):
    observed = np.isfinite(a)
    return binary_fill_holes(observed) & ~observed


def repair(a, region=None):
    """Apply the project's interpolator locally. Never extend the outer boundary."""
    lab, n = label(holes(a))
    if region is not None:
        ids = np.unique(lab[region])
        lab, n = label((lab > 0) & np.isin(lab, ids))
    for i, pair in enumerate(find_objects(lab), 1):
        # Small defects at star cores need a narrower kernel than the UV gap.
        size = max(s.stop - s.start for s in pair)
        sigma = 1 if size <= 6 else 5
        pad = 4 * sigma + 2
        sl = tuple(slice(max(0, s.start - pad), s.stop + pad) for s in pair)
        z = a[sl]
        mask = lab[sl] == i
        if mask.sum() > 600:
            raise ValueError("Unexpected hole size in native image")
        fixed = _fix_nans_and_edges(
            z.copy(), np.isfinite(z), stddev=sigma, preserve_nan=True
        )
        z[mask] = fixed[mask]
    assert np.all(np.isfinite(a[lab > 0]))
    return lab > 0, n


def save(path, header, layers):
    hd = [fits.PrimaryHDU()]
    for key, data, units in layers:
        h = fits.ImageHDU(data, header, name=key)
        h.header["BUNIT"] = units
        if key == "FOOTPRINT":
            h.header["MASKTYPE"] = "OBSERVED"
        h.header.add_history(
            "IC2163 display trial. See REPAIRED for interpolated pixels."
        )
        hd.append(h)
    fits.HDUList(hd).writeto(path, checksum=True)


def offsets(path, values, shape):
    # Same visit contribution model as ic2163_grid.bg_model. Stream the rows.
    out = np.empty(shape, "f4")
    with fits.open(path) as h:
        ctx = h["CON"].data
        for start in range(0, shape[0], 128):
            sub = ctx[:, start : start + 128].astype("uint32")
            acc = np.zeros(sub.shape[1:], "f4")
            count = np.zeros_like(acc)
            for k in range(48):
                valid = (sub[k // 32] >> (k % 32)) & 1
                acc += valid * np.float32(values[k // 6])
                count += valid
            out[start : start + 128] = acc / np.maximum(count, 1)
    return out


def coordinates(ref, w, shift, x, y, optical):
    u, v = x + shift[0], y + shift[1]
    if not optical:
        u, v = w.world_to_pixel_values(*ref.pixel_to_world_values(u, v))
    return u.astype("f4"), v.astype("f4")


def native(path, b, rec, d, ref, layer, fill):
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == rec["sha256"]
    a, w, unit = read(path)
    observed = np.isfinite(a)
    optical = b in BANDS[:4]
    flat = rec.get("background", {}).get("source") == "MIRI_flat_v4"
    if flat or b != "F770W":
        region = None
        if flat:
            # Include holes smaller than one analysis pixel in the luminance field.
            u, v = coordinates(
                ref,
                w,
                rec["shift_px"],
                np.array([0, 5039, 5039, 0]),
                np.array([0, 0, 2219, 2219]),
                False,
            )
            polygon = np.rint(np.column_stack([u, v])).astype("i4")
            roi = cv2.fillConvexPoly(np.zeros_like(observed, "u1"), polygon, 1)
            region = cv2.dilate(roi, np.ones((33, 33), "u1")).astype(bool)
        elif not optical:
            # Only native holes supporting missing pixels in our cropped field.
            yy, xx = np.nonzero(holes(layer))
            u, v = coordinates(ref, w, rec["shift_px"], 3 * xx + 1, 3 * yy + 1, False)
            pad = int(np.ceil(4 * rec["sigma_px"])) + 1
            region = tuple(
                slice(max(0, int(z.min()) - pad), int(z.max()) + pad + 1)
                for z in (v, u)
            )
        patched, n = repair(a, region)
        save(
            d / (b + ".fits"),
            w.to_header(),
            [
                ("SCI", a, unit),
                ("FOOTPRINT", observed.astype("u1"), "1"),
                ("REPAIRED", patched.astype("u1"), "1"),
            ],
        )
    else:
        patched, n = np.zeros_like(observed), 0
    if optical:
        a *= rec["conversion"]
    elif not flat:
        a -= offsets(path, rec["background"]["offsets"], a.shape)
    low, mass = blur(a, rec["sigma_px"])
    miss = holes(layer) & fill
    y, x = np.nonzero(miss)
    if len(x):
        u, v = coordinates(ref, w, rec["shift_px"], 3 * x + 1, 3 * y + 1, optical)
        assert cv2.remap(mass, u, v, cv2.INTER_LINEAR).min() > 0.95
        layer[miss] = cv2.remap(low, u, v, cv2.INTER_LINEAR).ravel()
    if b in ("F555W", "F814W", "F770W", "F1500W"):
        # Keep native data for luminance. Taper detail at unsupported edges.
        detail = (a - low) * np.clip((mass - 0.85) / 0.14, 0, 1)
        np.save(d / (b + "_detail.npy"), np.where(np.isfinite(a), low + detail, low))
    stats = {
        "components": int(n),
        "native": int(patched.sum()),
        "analysis": int(miss.sum()),
    }
    print(b, stats, flush=True)
    return stats


def run(v1, d, cache=None):
    cv2.setNumThreads(2)
    d.mkdir()
    grid = json.loads((v1 / "grid.json").read_text())
    fit = json.loads((v1 / "fit.json").read_text())

    def path(b):
        p = Path(grid[b]["file"])
        return p if cache is None else cache / p.name

    ref = WCS(fits.getheader(path("F555W"), "SCI"))
    records = {}
    with fits.open(v1 / "analysis.fits") as h:
        observed = h["FOOTPRINT"].data > 0
        fill = holes(np.where(observed, 1.0, np.nan))
        hdr = WCS(h["F555W"].header).to_header()
        hdr["PSFTARG"] = 0.645
        layers = []
        bits = np.zeros_like(observed, "u1")
        for i, b in enumerate(BANDS):
            a = h[b].data.astype("f4")
            old = np.isfinite(a)
            if b != "F1130W" or grid[b]["background"].get("source") == "MIRI_flat_v4":
                records[b] = native(path(b), b, grid[b], d, ref, a, fill)
            bits[~old & np.isfinite(a)] |= 1 << i
            layers.append((b, a, "MJy/sr"))
        assert np.array_equal(bits > 0, fill)
        masks = [
            ("FOOTPRINT", observed.astype("u1"), "1"),
            ("REPAIRED", fill.astype("u1"), "1"),
            ("BANDMASK", bits, "1"),
        ]
        save(d / "analysis_display.fits", hdr, layers + masks)
        samples = np.stack([a[fill] for _, a, _ in layers], 1)
        assert np.isfinite(samples).all()
    model = fit["models"]["split5_reg"]
    scale = np.array(fit["scale"])
    sol = project(samples / scale, np.array(model["basis"]) / scale, "split5_reg")
    with fits.open(v1 / "split5_reg.fits") as h:
        layers = []
        for key, col in zip(model["keys"], sol.T, strict=True):
            a = h[key].data.astype("f4")
            a[fill] = col
            layers.append((key, a, "MJy/sr"))
        noise = np.array(fit["noise_floor"])
        basis = np.array(model["basis"])
        for sl in [slice(None, -2), slice(-2, None)]:
            total = sol[:, sl].sum(1)
            strong = np.linalg.norm(sol[:, sl] @ basis[sl] / noise, axis=1) > 10
            for key, col in zip(model["keys"][sl], sol[:, sl].T, strict=True):
                a = h["FR_" + key].data.astype("f4")
                a[fill] = np.divide(
                    col, total, where=strong, out=np.full_like(col, np.nan)
                )
                layers.append(("FR_" + key, a, "1"))
        save(d / "split5_display.fits", hdr, layers + masks)
    records["common"] = {
        "count": int(fill.sum()),
        "components": label(fill)[1],
        "edge": int((~observed & ~fill).sum()),
    }
    (d / "repair.json").write_text(json.dumps(records, indent=2))
    print(records["common"])


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
