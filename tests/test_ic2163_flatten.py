import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from scripts.ic2163_background import fit_plane, plane
from scripts.ic2163_flatten import cross_validate, subtract_native


class TestFlat(unittest.TestCase):
    def test_robust_plane_and_holdout(self):
        x, y = np.mgrid[90:2700:128, 90:1900:128].reshape(2, -1)
        p = [0.1, -0.2, 5]
        t = np.column_stack([x, y, np.sign(y - 920), plane(p, x, y)])
        t[0, -1] += 10
        np.testing.assert_allclose(fit_plane(t), p, atol=1e-6)
        fold, res = cross_validate(t)
        self.assertEqual(len(set(fold)), 5)
        self.assertAlmostEqual(res[0], 10)
        np.testing.assert_allclose(res[1:], 0, atol=1e-6)
        with self.assertRaises(ValueError):
            cross_validate(t[y < 920])
        with self.assertRaises(ValueError):
            fit_plane(t[x == 90])

    def test_native_mask_and_negative_values(self):
        ref = WCS(naxis=2)
        ref.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        ref.wcs.crval = [10, -22]
        ref.wcs.crpix = [50, 60]
        ref.wcs.cdelt = [-0.00003, 0.00003]
        native = ref.deepcopy()
        native.wcs.crpix += [10, 20]
        hdr = native.to_header()
        hdr["COLTRIAL"] = True
        hdr["BUNIT"] = "MJy/sr"
        z = np.full((128, 128), 5, dtype="f4")
        z[:4] = np.nan
        z[64, 64] = 6
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.fits"
            out = Path(tmp) / "out.fits"
            fits.HDUList(
                [
                    fits.PrimaryHDU(z, hdr),
                    fits.ImageHDU(np.isfinite(z).astype("u1"), name="FOOTPRINT"),
                ]
            ).writeto(path)
            p = [1, 0, 6.55]
            flat, _ = subtract_native(path, out, p, ref)
            self.assertLess(flat[12, 120], 0)
            self.assertTrue(np.isnan(flat[:4]).all())
            self.assertAlmostEqual(flat[64, 64], 6 - plane(p, 54, 44), places=5)
            np.testing.assert_equal(fits.getdata(path), z)
