"""Mend the dimmed rims around filled bright MIRI cores.

Outlier rejection that emptied a core also lowered some pixels around it. The fill
kept those, so a core shows a broken ring. Here the official mosaic takes over a few
pixels beyond the gap and fades out, matched on an outer ring that was never touched.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

from scripts.ic2163_fill import resample
from scripts.ic2163_grid import BANDS, read

FULL, END, RING = 4, 11, 17  # Pixels of 0.05 arcsec from the gap.


def mend(a, marker, other, level=0.0):
    """Return the mended layer and the changed pixels. Estimated cores are left alone."""
    out, changed = a.copy(), np.zeros(a.shape, bool)
    join = cv2.dilate((marker > 0).astype("uint8"), np.ones((5, 5), "uint8"))
    n, label, stats, _ = cv2.connectedComponentsWithStats(join, connectivity=8)
    for k in range(1, n):
        x, y, w, h = (int(v) for v in stats[k][:4])
        s = np.s_[max(0, y - RING) : y + h + RING, max(0, x - RING) : x + w + RING]
        hole = (label[s] == k) & (marker[s] > 0)
        far = cv2.distanceTransform((~hole).astype("uint8"), cv2.DIST_L2, 5)
        near = far <= RING
        if (marker[s][near] == 2).any() or not np.isfinite(other[s][near] + a[s][near]).all():
            continue
        ring = near & (far > END) & (marker[s] == 0)
        if ring.sum() < 40 or np.median(a[s][ring]) < level:
            continue
        step = np.median((a[s] - other[s])[ring])
        t = np.clip((END - far) / (END - FULL), 0, 1)
        t = t * t * (3 - 2 * t)
        # A hole can sit inside another gap's fade, so start from the current state.
        out[s] = out[s] + t * (other[s] + step - out[s])
        changed[s] |= t > 0
    return out, changed


def main(root, src, dest):
    info = json.loads((src / "wide.json").read_text())
    dest.mkdir(parents=True, exist_ok=False)
    for b in BANDS[4:]:
        with fits.open(src / f"{b}.fits") as h:
            a, head = h[0].data.astype("f4"), h[0].header.copy()
            foot, marker = h["FOOTPRINT"].data.copy(), h["FILLED"].data.copy()
        _, ref, _ = read(src / f"{b}.fits")
        name = f"jw06553-o001_t001_miri_{b.lower()}_i2d.fits"
        official, w, _ = read(root / "00_MAST/JWST_6553_I2D" / name)
        other = resample(official, w, ref, a.shape, info[b]["shift_px"])
        out, changed = mend(a, marker, other)
        r = out[changed].sum() / a[changed].sum()
        print(b, "changed px", int(changed.sum()), "flux ratio there", round(float(r), 4))
        head["HISTORY"] = "Dimmed rims of filled cores blended into " + name
        planes = [
            fits.PrimaryHDU(out, head),
            fits.ImageHDU(foot, name="FOOTPRINT"),
            fits.ImageHDU(marker, name="FILLED"),
            fits.ImageHDU(changed.astype("uint8"), name="MENDED"),
        ]
        fits.HDUList(planes).writeto(dest / f"{b}.fits", checksum=True)
    (dest / "wide.json").write_text(json.dumps(info, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "src", "dest"):
        p.add_argument(k, type=Path)
    main(**vars(p.parse_args()))
