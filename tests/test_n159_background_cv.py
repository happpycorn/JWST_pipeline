import unittest

import numpy as np

from scripts.diagnose_n159_background_cv import _fit_corrections, _heldout_mask


class N159BackgroundCvTests(unittest.TestCase):
    def test_plane_is_recovered_from_same_sky_difference(self):
        y, x = np.mgrid[:128, :128]
        source = np.sin(x / 7) + np.cos(y / 11)
        plane = 2 + 0.5 * (2 * (x + 0.5) / 128 - 1) - 0.3 * (2 * (y + 0.5) / 128 - 1)
        corrected, report = _fit_corrections(source, source + plane, tile=16)
        np.testing.assert_allclose(corrected["plane"], source, atol=1e-12)
        self.assertLess(report["heldout_plane"]["median_abs"], 1e-12)
        self.assertGreater(report["heldout_constant"]["median_abs"], 0.1)

    def test_heldout_tiles_do_not_include_fit_tiles(self):
        mask = _heldout_mask((64, 64), tile=16)
        self.assertEqual(int(mask.sum()), 64 * 64 // 2)
        self.assertFalse(mask[0, 0])
        self.assertTrue(mask[0, 16])


if __name__ == "__main__":
    unittest.main()
