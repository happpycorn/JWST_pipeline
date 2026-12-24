"""Fill enclosed gaps of the wallpaper MIRI layers from the official mosaics.

The local coadds reject the cores of a few bright sources although every
exposure holds a value there. The official I2D of the same exposures keeps them.
Each gap takes the official values plus the median difference on its rim.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

from scripts.ic2163_grid import BANDS, read
from scripts.ic2163_wide import resample

RIM = 7  # Pixels of 0.05 arcsec around each gap.


def fill(a, other, reach=RIM):
    """Return the filled layer, a marker map and one record per gap."""
    gap = (~np.isfinite(a)).astype("uint8")
    n, label, stats, _ = cv2.connectedComponentsWithStats(gap, connectivity=8)
    out, marker, rows = a.copy(), np.zeros(a.shape, "uint8"), []
    high, wide = a.shape
    kernel = np.ones((2 * reach + 1,) * 2, "uint8")
    for k in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[k])
        if x == 0 or y == 0 or x + w == wide or y + h == high:
            continue  # Open to the frame edge, so not enclosed by data.
        s = np.s_[
            max(0, y - reach) : y + h + reach, max(0, x - reach) : x + w + reach
        ]
        inside = label[s] == k
        rim = cv2.dilate(inside.astype("uint8"), kernel) > 0
        rim &= np.isfinite(a[s]) & np.isfinite(other[s])
        todo = inside & np.isfinite(other[s])
        if rim.sum() < 40 or not todo.any():
            continue
        d = (a[s] - other[s])[rim]
        step = float(np.median(d))
        out[s][todo] = other[s][todo] + step
        marker[s][todo] = 1
        rows.append(
            {
                "x": x + w // 2,
                "y": y + h // 2,
                "pixels": int(todo.sum()),
                "left": int(area - todo.sum()),
                "offset": step,
                "rim_scatter": float(1.4826 * np.median(abs(d - step))),
                "rim_level": float(np.median(a[s][rim])),
                "peak": float(out[s][todo].max()),
            }
        )
    return out, marker, rows


def crown(a, hole):
    """Extend a bright core over a small hole with a quadratic in log flux.

    `core.alignment` interpolates with a Gaussian mean, which suits blank sky but
    leaves a dent in a bright peak. This follows the slope of the 5 px rim.
    """
    out = a.copy()
    rim = cv2.dilate(hole.astype("uint8"), np.ones((11, 11), "uint8")) > 0
    rim &= ~hole & np.isfinite(a) & (np.nan_to_num(a) > 0)
    v, u = np.nonzero(hole)
    cy, cx = v.mean(), u.mean()

    def terms(mask):
        y, x = np.nonzero(mask)
        y, x = (y - cy) / 10, (x - cx) / 10
        return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=1)

    fit = np.linalg.lstsq(terms(rim), np.log(a[rim]), rcond=None)[0]
    out[hole] = np.exp(terms(hole) @ fit)
    return out


def main(root, src, dest):
    cv2.setNumThreads(2)
    dest.mkdir(parents=True, exist_ok=False)
    info = json.loads((src / "wide.json").read_text())
    for b in BANDS[4:]:
        a, ref, _ = read(src / f"{b}.fits")
        name = f"jw06553-o001_t001_miri_{b.lower()}_i2d.fits"
        official, w, unit = read(root / "00_MAST/JWST_6553_I2D" / name)
        assert unit == "MJy/sr"
        other = resample(official, w, ref, a.shape, info[b]["shift_px"])
        out, marker, rows = fill(a, other)
        for row in rows:
            if row["left"]:
                s = np.s_[
                    max(0, row["y"] - 40) : row["y"] + 40,
                    max(0, row["x"] - 40) : row["x"] + 40,
                ]
                hole = ~np.isfinite(out[s])
                out[s] = crown(out[s], hole)
                marker[s][hole] = 2  # Estimated from the rim, not observed.
                row["estimated_peak"] = float(out[s][hole].max())
        keep = np.isfinite(a)
        assert np.array_equal(out[keep], a[keep])
        with fits.open(src / f"{b}.fits") as h:
            head = h[0].header
        head["HISTORY"] = "Enclosed gaps filled from " + name
        fits.HDUList(
            [
                fits.PrimaryHDU(out, head),
                fits.ImageHDU(np.isfinite(out).astype("uint8"), name="FOOTPRINT"),
                fits.ImageHDU(marker, name="FILLED"),
            ]
        ).writeto(dest / f"{b}.fits", checksum=True)
        info[b]["filled"] = rows
        top = sorted(rows, key=lambda r: -r["peak"])[:3]
        print(b, len(rows), int(marker.sum()), json.dumps(top), flush=True)
    (dest / "wide.json").write_text(json.dumps(info, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("src", type=Path)
    parser.add_argument("dest", type=Path)
    main(**vars(parser.parse_args()))
