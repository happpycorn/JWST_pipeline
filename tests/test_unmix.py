import unittest

import numpy as np

from targets import l483, n159
from Toolkit import unmix


class BasisTest(unittest.TestCase):
    def test_columns_and_filter_leaks(self):
        for target in (n159, l483):
            model = target.SPECTRUM
            n = len(model.bands)
            sample = np.tile(np.arange(1.0, n + 1)[:, None], (1, 100))
            basis, _, _, count = unmix.build_basis(model, sample)
            self.assertEqual((count, basis.shape), (100, (n, len(model.labels))))
            anchors = model.anchors
            np.testing.assert_allclose(basis[anchors, range(len(anchors))], np.add(anchors, 1.0))
            names = list(model.bands)
            for (narrow, broad), ratio in model.leaks.items():
                j = anchors.index(names.index(narrow), 3)
                column = basis[:, j]
                self.assertEqual(np.count_nonzero(column), 2)
                self.assertAlmostEqual(column[names.index(broad)] / column[anchors[j]], ratio)

    def test_sample_needs_a_common_positive_pixel(self):
        sample = np.ones((9, 3))
        sample[0] = np.nan
        with self.assertRaisesRegex(ValueError, "valid in every band"):
            unmix.build_basis(n159.SPECTRUM, sample)


class CoverageTest(unittest.TestCase):
    def test_original_coverage_wins_over_starnet_fill(self):
        starless = np.ones((9, 2, 2))
        original = starless.copy()
        original[0, 0, 0] = 0.0
        original[3, 0, 1] = 0.0  # F212N clip: keep the other layers.
        good, dead = unmix.usable(n159.SPECTRUM, starless, original)
        np.testing.assert_array_equal(good, [[False, True], [True, True]])
        np.testing.assert_array_equal(dead, [[False, True], [False, False]])

    def test_clipped_band_in_either_image_only_drops_its_own_layer(self):
        starless = np.ones((9, 1, 3))
        original = starless.copy()
        starless[3, 0, 0] = 0.0
        original[3, 0, 1] = 0.0
        good, dead = unmix.usable(n159.SPECTRUM, starless, original)
        self.assertTrue(good.all())
        np.testing.assert_array_equal(dead, [[True, True, False]])


if __name__ == "__main__":
    unittest.main()
