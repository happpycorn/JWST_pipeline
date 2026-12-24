import unittest

import numpy as np

from scripts.ic2163_grid import BANDS
from scripts.ic2163_junction import BOX, correction, detail, feather


class TestJunction(unittest.TestCase):
    def test_window(self):
        mask = feather((740, 1680))
        self.assertEqual(mask[454, 775], 1)
        self.assertEqual(mask[460, 535], 0)
        self.assertEqual(mask[325, 1075], 0)
        self.assertTrue(np.all((mask >= 0) & (mask <= 1)))
        mask[BOX] = 0
        self.assertFalse(mask.any())

    def test_constant_field_with_hole(self):
        a = np.full((160, 220), 4.0, "f4")
        a[60:68, 80:100] = np.nan
        observed = np.isfinite(a)
        np.testing.assert_allclose(detail(a, observed)[observed], 0, atol=3e-6)

    def test_ridge_requires_multiple_bands(self):
        a = np.ones((120, 180), "f4")
        ridge = a.copy()
        ridge[:, 85:95] = 3
        bands = {k: a for k in BANDS[4:]}
        observed = a > 0
        bands[BANDS[4]] = ridge
        q, _ = correction(a * 0.8, a, bands, observed)
        self.assertAlmostEqual(float(q[60, 90]), 0, places=5)
        bands[BANDS[5]] = ridge
        _, change = correction(a * 0.8, a, bands, observed)
        self.assertGreater(change[60, 90], change[60, 65])
        _, cool = correction(a * 0.3, a, bands, observed)
        np.testing.assert_equal(cool, 0)
