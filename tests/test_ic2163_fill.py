import unittest

import numpy as np

from scripts.ic2163_fill import crown, fill


class TestFill(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:80, :80]
        self.sky = (50 * np.exp(-((x - 40) ** 2 + (y - 40) ** 2) / 60)).astype("f4")

    def test_enclosed_gap_is_restored_with_the_rim_offset(self):
        a = self.sky - 0.3
        want = a.copy()
        a[36:44, 37:45] = np.nan
        out, marker, rows = fill(a, self.sky)
        np.testing.assert_allclose(out, want, atol=1e-4)
        self.assertEqual(marker.sum(), 64)
        self.assertAlmostEqual(rows[0]["offset"], -0.3, places=4)

    def test_crown_continues_a_bright_core(self):
        a = self.sky + 1.0
        hole = np.zeros(a.shape, bool)
        hole[37:44, 37:44] = True
        out = crown(np.where(hole, np.nan, a), hole)
        np.testing.assert_allclose(out[hole], a[hole], rtol=0.05)
        np.testing.assert_array_equal(out[~hole], a[~hole])

    def test_open_edges_stay_empty(self):
        a = self.sky.copy()
        a[:10] = np.nan
        out, marker, _ = fill(a, self.sky)
        self.assertTrue(np.isnan(out[:10]).all())
        self.assertFalse(marker.any())


if __name__ == "__main__":
    unittest.main()
