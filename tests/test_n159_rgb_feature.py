import unittest

import numpy as np

from scripts.run_n159_constrained_nmf import (
    H2_212_LEAK_IN_F210M,
    H2_470_LEAK_IN_F460M,
    LABELS,
    _f212_unusable,
    _projection_valid,
    build_basis,
    run,
)


class N159RgbFeatureTests(unittest.TestCase):
    def test_basis_has_three_rgb_knots_and_three_feature_columns(self):
        sample = np.tile(np.arange(1.0, 10.0)[:, None], (1, 100))
        basis, _, _, n_sample = build_basis(sample)

        self.assertEqual(n_sample, 100)
        self.assertEqual(basis.shape, (9, len(LABELS)))
        np.testing.assert_allclose(basis[[0, 4, 8], [0, 1, 2]], [1.0, 5.0, 9.0])
        self.assertEqual(np.count_nonzero(basis[:, 3]), 2)
        self.assertEqual(np.count_nonzero(basis[:, 4]), 1)
        self.assertEqual(np.count_nonzero(basis[:, 5]), 2)
        self.assertAlmostEqual(basis[2, 3] / basis[3, 3], H2_212_LEAK_IN_F210M)
        self.assertAlmostEqual(basis[8, 5] / basis[7, 5], H2_470_LEAK_IN_F460M)

    def test_basis_rejects_sample_without_common_positive_pixel(self):
        sample = np.ones((9, 3), dtype=float)
        sample[0] = np.nan
        with self.assertRaisesRegex(ValueError, "共同有效"):
            build_basis(sample)

    def test_full_frame_uses_original_coverage_not_starnet_fill(self):
        starless = np.ones((9, 2, 2), dtype=float)
        original = starless.copy()
        original[0, 0, 0] = 0.0
        original[3, 0, 1] = 0.0  # F212N clip: retain other layers
        valid = _projection_valid(starless, original)
        np.testing.assert_array_equal(valid, [[False, True], [True, True]])

    def test_f212_zero_in_either_image_excludes_h2_only(self):
        starless = np.ones((9, 1, 3), dtype=float)
        original = starless.copy()
        starless[3, 0, 0] = 0.0
        original[3, 0, 1] = 0.0
        valid = _projection_valid(starless, original)
        np.testing.assert_array_equal(valid, [[True, True, True]])
        np.testing.assert_array_equal(
            _f212_unusable(starless, valid, original), [True, True, False]
        )

    def test_full_frame_rejects_refitting_without_crop_basis(self):
        with self.assertRaisesRegex(ValueError, "不可重新估權重"):
            run(pattern="starless_R_*.fits", output="not-created", basis_from=None)


if __name__ == "__main__":
    unittest.main()
