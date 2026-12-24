import unittest

import numpy as np

from scripts.ic2163_palette import HR, RAMPS, Y, blend, chroma, palette, ramp


class TestPalette(unittest.TestCase):
    def test_display_y_shared_by_all_palettes(self):
        rng = np.random.default_rng(773)
        maps = rng.random((61, 52, 4), dtype=np.float32)
        light = rng.random(maps.shape[:2], dtype=np.float32)
        for _, opt, mir in HR + RAMPS:
            rgb = blend(light, chroma(maps, opt, mir, 0.65, 1.45, 1.83))
            self.assertTrue(np.all((rgb >= 0) & (rgb <= 1)))
            np.testing.assert_allclose(rgb @ Y, light, atol=3e-7)

    def test_hr_interpolate_before_color(self):
        # Equal instrument strength should reach warm white on the sequence.
        maps = np.array([[[0, 1, 0.5, 1]]], "f4")
        rgb = chroma(maps, *HR[3][1:], 1.0, 1.0, 1.83)
        np.testing.assert_allclose(rgb[0, 0], palette(HR[3][1])[3], atol=1e-6)
        # With no infrared contribution the blue optical endpoint remains.
        rgb = chroma(maps, *HR[3][1:], 0.0, 1.0, 1.83)
        np.testing.assert_allclose(rgb[0, 0], palette(HR[3][1])[0], atol=1e-6)

    def test_ramp_and_zero_saturation(self):
        p = palette("000000 ffffff 0000ff")
        np.testing.assert_allclose(ramp(np.array([0, 0.5, 1]), p), p, atol=1e-6)
        maps = np.ones((3, 4, 4), "f4")
        np.testing.assert_equal(chroma(maps, *HR[0][1:], 1, 0), np.ones((3, 4, 3)))
