"""Fast synthetic checks. No external observations, credentials or reference images."""

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile
from astropy.io import fits
from PIL import Image, JpegImagePlugin

from n159 import stars
from n159.__main__ import export, layer


class DisplayTest(unittest.TestCase):
    def test_catalog_order_and_tint(self):
        data = {
            "pos": np.array([[45, 16], [-2, 8]]),
            "core": np.array(
                [[10000, 10000, 0, 0, 0, 0], [0, 0, 10000, 0, 0, 0]], dtype="f"
            ),
            "wing": np.zeros((2, 6), "f"),
        }
        p = stars.catalog(data)
        self.assertTrue(p.flags.c_contiguous)
        np.testing.assert_array_equal(p[:, :2], data["pos"][::-1])
        self.assertGreater(p[0, 3], 0)
        self.assertLess(p[1, 3], 0)
        data["core"] = data["core"][:, :5]
        with self.assertRaises(ValueError):
            stars.catalog(data)

    def test_reference_envelope(self):
        y, x = np.mgrid[:340, :340]
        m = np.exp(-np.hypot(y - 169.62, x - 170) / 32)
        t, e = stars.profile(np.stack([m, m, m]))
        self.assertEqual(t.shape, (240, 300))
        self.assertEqual(e.shape, (300,))
        self.assertGreater(e[0], e[-1])
        self.assertTrue(np.all(np.diff(e) <= 0))
        self.assertLess(np.abs(t).max(), 0.01)

    def test_screen_and_white_highlights(self):
        sky = np.full((3, 2, 4), 0.25, dtype=np.float32)
        lc = np.zeros((2, 4, 2), "f")
        lc[0, 1] = [15, 0]
        lc[0, 2] = [5000, 4000]
        out = stars.composite(sky, lc)
        self.assertEqual(out.shape, (2, 4, 3))
        self.assertTrue((out[0, 0] == 16384).all())
        self.assertAlmostEqual(
            out[0, 1, 0] / 65535, 0.25 + 0.75 * np.arcsinh(1) / 5, places=4
        )
        self.assertTrue((out[0, 2] == 65535).all())
        self.assertEqual(sky.min(), 0.25)

    def test_fits_orientation_and_layer_identity(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch("n159.__main__.HEIGHT", 3),
            patch("n159.__main__.WIDTH", 5),
        ):
            p = Path(d) / "x.fits"
            a = np.arange(45, dtype="f").reshape(3, 3, 5)
            h = fits.Header(
                {"ROWORDER": "BOTTOM-UP", "STRETCH": "APPLIED", "LAYER": "test"}
            )
            fits.writeto(p, a, h)
            with layer(p, "test") as (v, _):
                np.testing.assert_array_equal(v, a[:, ::-1])
            with self.assertRaises(ValueError), layer(p, "wrong"):
                pass

    def test_non_square_export_and_rotated_jpeg(self):
        with tempfile.TemporaryDirectory() as d:
            a = np.zeros((24, 40, 3), np.uint16)
            a[:8, :8] = 65535
            export(a, Path(d), (0, 0, 40, 24))
            np.testing.assert_array_equal(
                tifffile.imread(next(Path(d).glob("*.tif"))), a
            )
            with Image.open(next(Path(d).glob("*rot180*.jpg"))) as im:
                self.assertTrue(im.info["icc_profile"])
                self.assertEqual(JpegImagePlugin.get_sampling(im), 0)
                self.assertEqual(im.getpixel((39, 23)), (255, 255, 255))

    def test_bad_native_inputs(self):
        with self.assertRaises(ValueError):
            stars.check_rect((0, -1, 1, 1))
        with self.assertRaises(ValueError):
            stars.render(np.zeros((1, 3)), np.zeros((240, 300)), np.zeros(300))
        with self.assertRaises(ValueError):
            stars.render(
                np.array([[4.0, 3.0, np.nan, 1.0]]), np.zeros((240, 300)), np.zeros(300)
            )

    @unittest.skipUnless(shutil.which("g++"), "C++ compiler needed")
    def test_off_frame_ray_and_crop_equivalence(self):
        # The brightest source is outside the crop. The narrow ray must still enter it.
        p = np.array(
            [[110.0, 26.0, 280000.0, 0.6], [160.25, 128.4, 170.0, -0.25]], dtype="d"
        )
        t = np.zeros((240, 300), "f")
        e = np.zeros(300, "f")
        full = stars.render(p, t, e, (0, 0, 220, 300), threads=2)
        tile = stars.render(p, t, e, (55, 91, 120, 168), threads=1)
        np.testing.assert_array_equal(full[91:259, 55:175], tile)
        self.assertGreater(tile[0, 53:58, 0].max(), 1.0)
