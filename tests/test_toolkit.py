"""Exercise the same image operations and parser as python -m Toolkit."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

from Toolkit.__main__ import parser, run
from Toolkit.color import luminance


class LayersTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.grid = fits.Header(dict(CTYPE1="RA---TAN", CTYPE2="DEC--TAN",
                                     CRPIX1=2., CRPIX2=3., CDELT1=-0.01, CDELT2=0.01))
        self.a = np.full((258, 9), 0.25, dtype="f")

    def write(self, name, data, mask=None, **extra):
        hdr = self.grid.copy()
        hdr.update(extra)
        layers = [fits.PrimaryHDU(data, hdr)]
        if mask is not None:
            layers.append(fits.CompImageHDU(mask, name="FOOTPRINT"))
        path = self.root / name
        fits.HDUList(layers).writeto(path)
        return path

    def apply(self, name, *args):
        path = self.root / name
        run(parser().parse_args([*map(str, args), "-o", str(path)]))
        with fits.open(path) as hdus:
            self.assertTrue(all(h.verify_checksum() == 1 for h in hdus))
            self.assertEqual(hdus[0].header["CRPIX2"], 3.)
            self.assertEqual(hdus["FOOTPRINT"].header["MASKTYPE"], "VALID")
            self.assertEqual(hdus["FOOTPRINT"].shape, self.a.shape)
        return path

    def test_psf_shift_overlap_and_signed_subtraction(self):
        band = self.write("band.fits", self.a, BUNIT="MJy/sr")
        psf = self.write("psf.fits", np.pad([[2.]], 1))
        cat = self.root / "stars.csv"
        cat.write_text("x,y,flux\n4,255.5,4\n4,256,1\n0,0,1\n")
        model = self.apply("model.fits", "star-model", band, "--catalog", cat, "--psf", psf)
        expected = np.zeros_like(self.a)
        expected[255:257, 4] = [2, 3]
        expected[0, 0] = 1
        np.testing.assert_array_equal(fits.getdata(model), expected)
        residual = self.apply("diff.fits", "subtract-stars", band, model)
        np.testing.assert_array_equal(fits.getdata(residual), self.a - expected)
        self.assertEqual(fits.getheader(residual)["BUNIT"], "MJy/sr")

    def test_edge_model_does_not_renormalize(self):
        band = self.write("band.fits", self.a)
        psf = self.write("psf.fits", np.ones((3, 3)))
        cat = self.root / "stars.csv"
        cat.write_text("x,y,flux\n-1,3,9\n")
        model = self.apply("m.fits", "star-model", band, "--catalog", cat, "--psf", psf)
        self.assertEqual(fits.getdata(model).sum(), 3)

    def test_rgb_uses_intersection(self):
        mask = np.ones_like(self.a, dtype="uint8")
        mask[0, 0] = 0
        red = self.write("r.fits", self.a, mask)
        g = self.a * 2
        g[-1, -1] = np.nan
        green = self.write("g.fits", g)
        blue = self.write("b.fits", self.a * 0)
        path = self.apply("rgb.fits", "rgb", red, green, blue)
        rgb = fits.getdata(path)
        np.testing.assert_array_equal(rgb[:, 1, 2], [0.25, 0.5, 0])
        self.assertTrue(np.isnan(rgb[:, 0, 0]).all() and np.isnan(rgb[:, -1, -1]).all())
        self.assertEqual(fits.getdata(path, "FOOTPRINT").sum(), self.a.size - 2)
        with self.assertRaises(FileExistsError):
            self.apply("rgb.fits", "rgb", red, green, blue)

    def test_black_reference_gamut_protection_and_screen(self):
        c = np.zeros((3, *self.a.shape), dtype="f")
        c[0, 1:] = 1
        ref = self.write("color.fits", c)
        y = self.write("y.fits", self.a * 3)
        image = self.apply("new.fits", "recolor", y, ref)
        rgb = fits.getdata(image)
        np.testing.assert_allclose(luminance(rgb), 0.75, atol=1e-6)
        np.testing.assert_allclose(rgb[:, 0], 0.75)
        self.assertEqual(rgb[0, 1, 0], 1)
        stars = self.apply("screen.fits", "screen", image, ref)
        np.testing.assert_array_equal(fits.getdata(stars), rgb + (1 - rgb) * c)

    def test_refuse_mismatched_grids_units_ranges_or_empty_coverage(self):
        f = self.write("a.fits", self.a)
        for i, kwargs in enumerate([dict(CRPIX1=3.), dict(ROWORDER="BOTTOM-UP"),
                                    dict(BUNIT="MJy/sr")]):
            b = self.write(f"b{i}.fits", self.a, **kwargs)
            with self.assertRaises(ValueError):
                self.apply("bad.fits", "subtract-stars", f, b)
        empty = self.write("empty.fits", self.a, np.zeros_like(self.a, dtype="uint8"))
        with self.assertRaisesRegex(ValueError, "No common"):
            self.apply("bad.fits", "rgb", f, f, empty)
        bright = self.write("c.fits", np.stack([self.a] * 3) * 10)
        with self.assertRaisesRegex(ValueError, "display"):
            self.apply("bad.fits", "screen", bright, bright)
        self.assertFalse((self.root / "bad.fits").exists())
