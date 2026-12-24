import unittest

import numpy as np
from astropy.wcs import WCS

from scripts.ic2163_wide import resample


def tan(scale, crpix):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [94.1, -21.37]
    w.wcs.cdelt = [-scale / 3600, scale / 3600]
    w.wcs.crpix = crpix
    return w


class TestWideResampling(unittest.TestCase):
    def test_signed_plane_and_gap_survive(self):
        y, x = np.mgrid[:60, :60]
        a = (0.02 * (x - 30) - 0.01 * (y - 30)).astype("f4")
        a[20:24, 20:24] = np.nan
        src, ref = tan(0.10, [31, 31]), tan(0.05, [51, 51])
        out = resample(a, src, ref, (101, 101), (0, 0))
        v, u = np.mgrid[:101, :101]
        want = 0.02 * (u - 50) / 2 - 0.01 * (v - 50) / 2
        ok = np.isfinite(out)
        self.assertLess(out[ok].min(), 0)
        self.assertFalse(ok[32:36, 32:36].any())
        far = ok & (np.hypot(u - 33, v - 33) > 14)
        np.testing.assert_allclose(out[far], want[far], atol=2e-3)

    def test_shift_moves_the_source(self):
        a = np.zeros((60, 60), "f4")
        a[30, 30] = 1
        w = tan(0.05, [31, 31])
        out = resample(a, w, w, (60, 60), (3, -2))
        self.assertEqual(np.unravel_index(np.nanargmax(out), out.shape), (32, 27))


if __name__ == "__main__":
    unittest.main()
