import unittest

import numpy as np
from astropy.io import fits

from scripts.diagnose_n159_line_contrast import (
    _binned_band, _colour_ratio, _crop_origin, _line_residual, _tile_baselines,
)


class N159LineContrastTests(unittest.TestCase):
    def test_line_residual_accounts_for_reference_filter_leakage(self):
        continuum = np.array([10.0, 15.0])
        line = np.array([2.0, -1.0])
        ratio = 1.05
        leakage = 0.2
        on = continuum + line
        off = continuum / ratio + leakage * line
        np.testing.assert_allclose(_line_residual(on, off, ratio, leakage), line)

    def test_flat_spectrum_has_unit_colour(self):
        images = {2: np.full((2, 2), 3.0), 5: np.full((2, 2), 3.0)}
        np.testing.assert_allclose(_colour_ratio(images, 2, 5, 3, 4), 1.0)

    def test_original_coverage_masks_starnet_filled_pixels(self):
        starless = np.ones((4, 4), dtype=np.float32)
        original = starless.copy()
        original[0, 0] = 0.0
        original[2:, 2:] = 0.0
        mean, fraction = _binned_band(starless, original, 0, 0, (4, 4), 2)
        self.assertAlmostEqual(float(fraction[0, 0]), 0.75)
        self.assertAlmostEqual(float(mean[0, 0]), 1.0)
        self.assertTrue(np.isnan(mean[1, 1]))

    def test_siril_bottom_origin_is_converted_to_numpy_top_origin(self):
        header = fits.Header()
        header["NAXIS1"] = 4
        header["NAXIS2"] = 3
        header.add_history("Crop (x=2, y=4, w=4, h=3)")
        self.assertEqual(_crop_origin(header, (12, 10)), (2, 5))

    def test_tile_baselines_retain_signed_offsets(self):
        image = np.zeros((40, 40), dtype=float)
        image[:20] = -2.0
        image[20:] = 3.0
        summary = _tile_baselines(image, tiles=2)
        self.assertEqual(summary["n_tiles"], 4)
        self.assertLess(summary["tile_median_p10_p50_p90"][0], 0)
        self.assertGreater(summary["tile_median_p10_p50_p90"][2], 0)


if __name__ == "__main__":
    unittest.main()
