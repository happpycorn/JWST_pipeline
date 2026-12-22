import unittest

import numpy as np

from scripts.run_l483_rgb_narrow import (
    H2_470_LEAK_IN_F444W,
    LABELS,
    PAA_187_LEAK_IN_F200W,
    build_basis,
)


class L483RgbNarrowTests(unittest.TestCase):
    def test_basis_has_three_rgb_knots_and_two_line_columns(self):
        sample = np.tile(np.arange(1.0, 7.0)[:, None], (1, 100))
        basis, _, _, n_sample = build_basis(sample)

        self.assertEqual(n_sample, 100)
        self.assertEqual(basis.shape, (6, len(LABELS)))
        np.testing.assert_allclose(basis[[0, 3, 4], [0, 1, 2]], [1.0, 4.0, 5.0])
        self.assertEqual(np.count_nonzero(basis[:, 3]), 2)
        self.assertEqual(np.count_nonzero(basis[:, 4]), 2)
        self.assertAlmostEqual(basis[2, 3] / basis[1, 3], PAA_187_LEAK_IN_F200W)
        self.assertAlmostEqual(basis[4, 4] / basis[5, 4], H2_470_LEAK_IN_F444W)


if __name__ == "__main__":
    unittest.main()
