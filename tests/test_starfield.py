"""Synthetic checks for star detection, the star layer and the picture files."""

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, JpegImagePlugin
from scipy import ndimage as nd

from targets import l483
from targets.__main__ import Paths
from Toolkit import export, finish, starfield, starfind

FIELD = l483.star_field(Paths(Path(), Path()))
SCALE = np.array(FIELD.scale)


class CatalogTest(unittest.TestCase):
    def test_amplitude_and_tint(self):
        core = np.array([[10000, 10000, 0, 0, 0, 0], [0, 0, 10000, 0, 0, 0]], "f4")
        light, tint = starfield.amplitude(core, np.zeros_like(core))
        p = starfield.catalog(np.array([[45, 16], [-2, 8]]), light, tint)
        self.assertTrue(p.flags.c_contiguous)
        np.testing.assert_array_equal(p[:, :2], [[-2, 8], [45, 16]])
        self.assertGreater(p[0, 3], 0)
        self.assertLess(p[1, 3], 0)

    def test_soften_keeps_order(self):
        t = np.linspace(-0.9, 0.9, 31)
        s = starfind.soften(FIELD, t)
        self.assertTrue((np.diff(s) > 0).all())
        self.assertLess(s[-1], t[-1])

    def test_measure_recovers_flux_on_a_background(self):
        r = starfind.radius(starfind.HALF)
        p = np.exp(-(r**2) / 4)
        p = (p / p[r < 4].sum()).astype("f4")
        im = np.full((160, 160), 7.0, "f4")
        im[40:121, 40:121] += 30 * p
        core, wing, corr, cover = starfind.measure(
            im, p, np.array([80.0]), np.array([80.0]), FIELD.unit
        )
        expected = 30 * (p * np.clip(4 - r, 0, 1)).sum() * FIELD.unit
        self.assertAlmostEqual(core[0] / expected, 1, delta=0.01)
        self.assertAlmostEqual(wing[0], 0, delta=0.05)
        self.assertGreater(corr[0], 0.99)
        self.assertEqual(cover[0], 1)

    def test_clipped_star_is_fitted_from_its_wings(self):
        r = starfind.radius(starfind.HALF)
        p = (1 + (r / 2) ** 2) ** -1.5
        p = p / p[r < 4].sum()
        t = 500 * p + 3
        t[r < 7] = np.nan
        hole = nd.distance_transform_edt(np.isfinite(t))
        # The transform is zero inside gaps, so pixels next to them are dropped too.
        self.assertAlmostEqual(starfind.outer_fit(t, p, r, hole) / 500, 1, delta=1e-3)

    def test_missing_band_takes_field_colour(self):
        core = np.tile(SCALE[:, None] * 100, (1, 2))
        measured = np.ones((6, 2), bool)
        measured[3:, 1] = False
        core[3:, 1] = np.nan
        out, _ = starfind.impute(FIELD, core, np.zeros_like(core), measured)
        np.testing.assert_allclose(out[:, 1], out[:, 0])


@unittest.skipUnless(shutil.which("g++"), "C++ compiler needed")
class RenderTest(unittest.TestCase):
    def test_spikes_follow_the_requested_angle(self):
        p = np.array([[200.0, 200.0, 3e5, 0.0]])
        im = starfield.render(p, (0, 0, 401, 401), -58.15, threads=2)[..., 0]
        for angle, strong in ((1.85, 1), (61.85, 1), (121.85, 1), (91.85, 0.105)):
            a = np.deg2rad(angle)  # counter-clockwise on a top-down canvas
            at = [[200 - 150 * np.sin(a)], [200 + 150 * np.cos(a)]]
            v = nd.map_coordinates(im, at, order=1)[0]
            if strong == 1:
                main = v
            self.assertAlmostEqual(v / main, strong, delta=0.06)

    def test_off_frame_ray_and_crop_equivalence(self):
        # The brightest source is outside the crop. The narrow ray must still enter it.
        p = np.array([[110.0, 26.0, 280000.0, 0.6], [160.25, 128.4, 170.0, -0.25]])
        full = starfield.render(p, (0, 0, 220, 300), threads=2)
        tile = starfield.render(p, (55, 91, 120, 168), threads=1)
        np.testing.assert_array_equal(full[91:259, 55:175], tile)
        self.assertGreater(tile[0, 53:58, 0].max(), 1.0)

    def test_bad_inputs(self):
        for points, rect in (
            (np.zeros((1, 3)), (0, 0, 4, 4)),
            (np.array([[4.0, 3.0, np.nan, 1.0]]), (0, 0, 4, 4)),
            (np.zeros((1, 4)), (0, 0, 0, 4)),
        ):
            with self.assertRaises(ValueError):
                starfield.render(points, rect)


class PictureTest(unittest.TestCase):
    def test_screen_and_white_highlights(self):
        sky = np.full((3, 2, 4), 0.25, dtype=np.float32)
        lc = np.zeros((2, 4, 2), "f")
        lc[0, 1] = [15, 0]
        lc[0, 2] = [5000, 4000]
        out = starfield.composite(sky, lc)
        self.assertEqual(out.shape, (2, 4, 3))
        self.assertTrue((out[0, 0] == 16384).all())
        self.assertAlmostEqual(out[0, 1, 0] / 65535, 0.25 + 0.75 * np.arcsinh(1) / 5, places=4)
        self.assertTrue((out[0, 2] == 65535).all())
        self.assertEqual(sky.min(), 0.25)

    def test_exports_round_trip(self):
        a = np.zeros((24, 40, 3), np.uint16)
        a[:8, :8] = 65535
        with tempfile.TemporaryDirectory() as d:
            export.tiff16(Path(d) / "a.tif", a)
            np.testing.assert_array_equal(tifffile.imread(Path(d) / "a.tif"), a)
            export.jpeg(Path(d) / "a.jpg", np.uint8(a >> 8)[::-1, ::-1])
            with Image.open(Path(d) / "a.jpg") as im:
                self.assertTrue(im.info["icc_profile"])
                self.assertEqual(JpegImagePlugin.get_sampling(im), 0)
                self.assertEqual(im.getpixel((39, 23)), (255, 255, 255))

    def test_crop_is_centered_on_the_row_and_full(self):
        good = np.ones((100, 120), bool)
        good[:20], good[:, 110:] = False, False
        t, b, l, r = finish.largest(good, 55)
        self.assertEqual((t + b - 1, l, r), (110, 0, 110))
        self.assertTrue(good[t:b, l:r].all() and t == 20)


if __name__ == "__main__":
    unittest.main()
