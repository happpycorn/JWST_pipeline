import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

from scripts.ic2163_grid import listed, read


class TestGridInputs(unittest.TestCase):
    def test_display_layer_keeps_sign_and_gaps(self):
        a = np.array([[-1.5, 2.0], [np.nan, 3.0]], "f4")
        hdu = fits.ImageHDU(a, name="DISPLAY")
        hdu.header["BUNIT"] = "x"
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "a.fits"
            fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)
            out, _, unit = read(path)
        np.testing.assert_array_equal(out, a)
        self.assertEqual(unit, "x")

    def test_manifest_names_may_have_a_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "SHA256SUMS"
            path.write_text("ab  ./one.fits\ncd  two.fits\n")
            self.assertEqual(listed(path), {"one.fits": "ab", "two.fits": "cd"})


if __name__ == "__main__":
    unittest.main()
