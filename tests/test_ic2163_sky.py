import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from scripts.ic2163_sky import BIN, VISIT, at, crossfit, fill, levels, solve, write


class TestSky(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        y, x = np.mgrid[:64, :60]
        self.p = 0.2 * np.sin(x / 9) + 0.1 * np.cos(y / 14)
        self.p -= self.p.mean()

    def test_solve_with_gaps_and_outliers(self):
        level = self.rng.normal(size=48)
        common = self.rng.normal(size=900)
        d = level[:, None] + common + self.rng.normal(0, 0.01, (48, 900))
        d[self.rng.random(d.shape) < 0.5] = np.nan
        d[3, :40] += 5
        got, c = solve(d)
        np.testing.assert_allclose(got - got.mean(), level - level.mean(), atol=0.01)
        np.testing.assert_allclose(c, common - common.mean(), atol=0.03)

    def test_repeated_pattern_removed_but_one_visit_kept(self):
        d = self.p + self.rng.normal(0, 0.005, (48, 64, 60)) + VISIT[:, None, None]
        y, x = np.mgrid[:64, :60]
        blob = 0.1 * np.exp(-0.5 * ((x - 30) ** 2 + (y - 30) ** 2) / 36)
        d[VISIT == 2] += blob
        p, n = crossfit(d)
        self.assertEqual(p.shape, (8, 64, 60))
        self.assertTrue((n == 7).all())
        inner = np.s_[6:-6, 6:-6]
        mean = d[VISIT == 2].mean(0) - p[2]
        mean -= np.median(mean)
        self.assertLess(np.std((mean - blob)[inner]), 0.01)

    def test_levels_join_unequal_exposures(self):
        sky = np.zeros(400)
        sky[200:] = 1.5
        offsets = np.linspace(-1, 1, 48)
        d = np.tile(sky, (48, 1)) + offsets[:, None]
        d[VISIT == 1, :200] = np.nan  # no blank sky, tied by shared bright cells
        blank = np.arange(400) < 200
        got = levels(d, blank, np.ones(400, bool))
        np.testing.assert_allclose(got, offsets, atol=1e-3)

    def test_fill_and_sampling(self):
        z = self.p.astype("f4")
        z[20:26] = np.nan
        self.assertTrue(np.isfinite(fill(z)).all())
        ramp = np.tile(np.arange(60, dtype="f4"), (64, 1))
        pos = np.array([[[(BIN - 1) / 2 + 5 * BIN]], [[100.0]]])
        self.assertAlmostEqual(float(at(ramp, pos)[0, 0]), 5, places=5)

    def test_write_keeps_footprint_sign_and_sum(self):
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.wcs.cdelt = [-3e-5, 3e-5]
        z = np.full((40, 50), 0.2, "f4")
        z[:5] = np.nan
        z[8, 8] = -3
        h = w.to_header()
        h["BUNIT"], h["COLTRIAL"] = "MJy/sr", True
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "03_miri_columns_v3").mkdir()
            foot = fits.ImageHDU(np.isfinite(z).astype("u1"), name="FOOTPRINT")
            fits.HDUList([fits.PrimaryHDU(z, h), foot]).writeto(
                root / "03_miri_columns_v3/F770W_columns.fits"
            )
            out = root / "a.fits"
            write(root, "F770W", out, np.full(z.shape, 0.5, "f4"), np.zeros((8, 2, 2)))
            with fits.open(out) as f:
                self.assertEqual(f[0].header["BGTYPE"], "DETPAT")
                np.testing.assert_equal(np.isfinite(f[0].data), np.isfinite(z))
                self.assertAlmostEqual(float(f[0].data[8, 8]), -3.5, places=5)


if __name__ == "__main__":
    unittest.main()
