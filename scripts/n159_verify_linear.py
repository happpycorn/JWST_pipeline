import sys
from pathlib import Path

import n159_linear as nl
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

d = Path(sys.argv[1])
out = Path(sys.argv[2])
ref = WCS(fits.getheader(d / nl.REF))
ny, nx = nl.FULL


def sample(path):
    with fits.open(path) as hd:
        hd.verify("exception")
        h = hd[0].header
        info = hd.fileinfo(0)
        assert info["datSpan"] + info["datLoc"] == path.stat().st_size
        assert h["BITPIX"] == -32
        half = path.parent.name == "Components"
        sy, sx = nl.HALF if half else nl.FULL
        assert (h["NAXIS2"], h["NAXIS1"]) == (sy, sx)
        if path.parent.name != "Work":
            pos = np.array([[0, 0], [sx // 2, sy // 2], [sx - 1, sy - 1]])
            np.testing.assert_allclose(
                WCS(h, naxis=2).all_pix2world(pos, 0),
                ref.all_pix2world(pos * 2 + 0.5 if half else pos, 0),
                rtol=0,
                atol=1e-8,
            )
        planes = h.get("NAXIS3", 1)
        assert planes == (3 if "_RGB" in path.name else 1)
    with path.open("rb") as f:
        a = []
        for p in range(planes):
            for y in np.linspace(0, sy - 5, 15, dtype=int):
                f.seek(info["datLoc"] + 4 * sx * (sy * p + y))
                a.append(np.frombuffer(f.read(4 * 5 * sx), dtype=">f4"))
    r = np.concatenate(a).reshape(planes, -1).astype("f")
    assert np.isfinite(r).any() and not np.isinf(r).any() and np.nanmax(r) > 0
    assert np.all(np.isfinite(r) == np.isfinite(r[0]))
    return r


for i, band in enumerate(nl.nc.NAMES, 1):
    short = band.split(";")[-1]
    path = out / "Bands" / f"{short}_Starless.fits"
    a = sample(d / "Work" / f"R_{i:05}.fits")
    b = sample(d / "Work" / f"starless_R_{i:05}.fits")
    star = sample(out / "Bands" / f"{short}_Stars.fits")
    neb = sample(path)
    ok = (a != 0) & np.isfinite(a) & np.isfinite(b)
    assert np.array_equal(ok, np.isfinite(star)) and np.array_equal(
        ok, np.isfinite(neb)
    )
    assert np.array_equal(b[ok], neb[ok]) and np.array_equal((a - b)[ok], star[ok])
    err = abs((star + neb)[ok] - a[ok])
    assert np.all(err <= 2 * np.finfo("f").eps * (abs(star[ok]) + abs(neb[ok])))
    print(
        short,
        ok.sum(),
        "valid pixels, max |sum-R|",
        err.max(),
        "negatives",
        (star < 0).sum(),
        flush=True,
    )
assert len(list(out.rglob("*.fits"))) == 31
before = sample(out / "Stars_L_before.fits")
after = sample(out / "Stars_L_reshaped.fits")
np.testing.assert_array_equal(after, sample(d / nl.REF))
assert np.array_equal(np.isfinite(before), np.isfinite(after))
print(
    "L before vs after, pixels changed", np.sum(np.isfinite(before) & (before != after))
)
for p in sorted((out / "Components").glob("*.fits")):
    data = sample(p)
    print(p.name, np.isfinite(data).sum(), np.nanmin(data), np.nanmax(data))
rgb = sample(out / "Stars_RGB.fits")
ok = np.isfinite(rgb[0])
assert (rgb[:, ok] >= 0).all()
np.testing.assert_allclose(
    (rgb[0, ok] + 12 * rgb[1, ok]) / 13, after[0, ok], rtol=4e-7, atol=1.0e-12
)
print("RGB stars", ok.sum(), np.nanmax(rgb))
for k in ("A", "B", "C", "B_preStretch"):
    a = sample(out / f"Nebula_{k}_RGB.fits")
    assert np.array_equal(ok, np.isfinite(a[0]))
    print(k, "min, median, max", np.nanmin(a), np.nanmedian(a), np.nanmax(a))
assert np.array_equal(ok, np.isfinite(sample(d / "15_N159_color/N159_B_RGB.fits")[0]))
print(
    "FITS dimensions, WCS, RGB footprints, star luminance and signed residual tests passed"
)
