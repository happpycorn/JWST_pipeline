import unittest

import numpy as np

from scripts import l483_crop as crop
from scripts import l483_trust as trust


class L483TrustTests(unittest.TestCase):
    def test_stars_get_no_correction_and_cloud_keeps_it(self):
        w = trust.star_weight((120, 160), [(50, 60)])
        self.assertEqual((w[60, 50], w[60, 50 + trust.RADIUS - 1], w[60, 120]), (0, 0, 1))
        self.assertTrue((np.diff(w[60, 50:100]) >= 0).all())
        before = np.zeros((120, 160), "f4")
        wide = np.tile(np.sin(np.arange(160) * 2 * np.pi / 12), (120, 1)).astype("f4")
        out = trust.trusted(before, wide, w)
        self.assertGreater(abs(out[:, 100:150]).max(), 0.85)
        self.assertEqual(out[60, 50], 0)

    def test_finest_scale_is_dropped_and_gaps_stay(self):
        before = np.ones((60, 60), "f4")
        before[:, :5] = np.nan
        y, x = np.mgrid[:60, :60]
        after = before + (-1.0) ** (x + y)
        out = trust.trusted(before, after, np.ones((60, 60), "f4"))
        np.testing.assert_array_equal(np.isnan(out), np.isnan(before))
        self.assertLess(abs(out[10:50, 15:50] - 1).max(), 0.05)

    def test_crop_is_centered_on_the_row_and_full(self):
        good = np.ones((100, 120), bool)
        good[:20], good[:, 110:] = False, False
        t, b, l, r = crop.largest(good, 55)
        self.assertEqual((t + b - 1, l, r), (110, 0, 110))
        self.assertTrue(good[t:b, l:r].all() and t == 20)


if __name__ == "__main__":
    unittest.main()
