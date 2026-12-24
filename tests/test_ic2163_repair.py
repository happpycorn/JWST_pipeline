import unittest

import numpy as np

from scripts.ic2163_repair import repair


class TestRepair(unittest.TestCase):
    def test_signed_pixels_and_boundary(self):
        a = np.full((72, 72), -0.2, "f4")
        a[:15, 4] = np.nan
        a[36:40, 36:40] = np.nan
        a[12, 12] = 0
        orig = a.copy()
        mask, n = repair(a)
        self.assertEqual(n, 1)
        self.assertEqual(mask.sum(), 16)
        np.testing.assert_equal(a[~mask], orig[~mask])
        np.testing.assert_allclose(a[mask], -0.2, atol=1e-6)

    def test_native_crop_excludes_other_holes(self):
        a = np.full((88, 88), 3.0, "f4")
        a[3, 4] = np.nan
        a[31:52, 31:52] = np.nan
        mask, n = repair(a, (slice(32, 40), slice(32, 40)))
        self.assertEqual(n, 1)
        self.assertTrue(np.isnan(a[3, 4]))
        self.assertEqual(mask.sum(), 441)
        np.testing.assert_allclose(a[mask], 3.0, atol=1e-6)
