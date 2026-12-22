import unittest
from pathlib import Path

import numpy as np

from scripts.diagnose_n159_split_half import (
    _exposure_number, _line_contrast, _match_scalar_offsets, _repeatability,
)


class N159SplitHalfTests(unittest.TestCase):
    def test_exposure_number_is_independent_of_activity(self):
        first = Path("jw05114010002_02101_00003_nrca4_amp2_tweakreg.fits")
        second = Path("jw05114010002_02105_00003_nrca4_amp2_tweakreg.fits")
        self.assertEqual(_exposure_number(first), 3)
        self.assertEqual(_exposure_number(second), 3)

    def test_line_contrast_leakage_correction(self):
        line = np.full((4, 4), 2.0)
        continuum = np.full((4, 4), 10.0)
        np.testing.assert_allclose(
            _line_contrast(continuum + line, continuum + 0.2 * line, 0.2), line
        )

    def test_identical_halves_have_zero_difference(self):
        plane = np.arange(400, dtype=np.float32).reshape(20, 20)
        summary = _repeatability(plane, plane)
        self.assertEqual(summary["common_pixels"], 400)
        self.assertAlmostEqual(summary["raw_correlation"], 1.0)
        self.assertAlmostEqual(summary["A_minus_B_mad"], 0.0)

    def test_scalar_matching_only_removes_constant_exposure_offsets(self):
        base = np.arange(400, dtype=np.float32).reshape(20, 20)
        single = {i: base + offset for i, offset in enumerate((0, 2, -3, 5), start=1)}
        matched, offsets = _match_scalar_offsets(single)
        self.assertEqual(offsets, {1: 0.0, 2: 2.0, 3: -3.0, 4: 5.0})
        for image in matched.values():
            np.testing.assert_array_equal(image, base)


if __name__ == "__main__":
    unittest.main()
