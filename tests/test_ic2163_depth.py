import unittest

import numpy as np

from scripts.ic2163_depth import decode, encode, enhance, f_color, relight, smooth_color
from scripts.ic2163_palette import HR, Y, chroma


class TestDepth(unittest.TestCase):
    def test_linear_luminance_and_gamut(self):
        rng = np.random.default_rng(2163)
        x = rng.random((40, 71, 3), dtype=np.float32)
        y = rng.random((40, 71), dtype=np.float32)
        x[:, 0] = 0
        y[0] = 0
        y[-1] = 1
        rgb = relight(x, y)
        self.assertTrue(np.all((rgb >= 0) & (rgb <= 1)))
        np.testing.assert_allclose(decode(rgb) @ Y, y, atol=1e-6)
        np.testing.assert_allclose(encode(decode(x)), x, atol=1e-6)

    def test_constant_edges(self):
        valid = np.ones((360, 600), bool)
        valid[:, :40] = False
        z = np.full(valid.shape, 0.4, "f4")
        z[~valid] = 0
        np.testing.assert_allclose(enhance(z, valid), z, atol=1e-6)
        smooth = smooth_color(z, valid.astype("f4"), 5)
        np.testing.assert_allclose(smooth[valid], 0.4, atol=1e-6)

    def test_f_baseline_and_smoothing(self):
        rng = np.random.default_rng(17)
        maps = rng.random((91, 125, 4), dtype=np.float32)
        valid = np.ones(maps.shape[:2], bool)
        params = {"ramps": HR, "settings": {"gain": 0.65, "exponent": 1.83}}
        original = f_color(maps, valid, params, "F")
        np.testing.assert_allclose(
            original, chroma(maps, *HR[5][1:], 0.65, 1.0, 1.83), atol=1e-6
        )
        valid[:, 0] = False
        for code in ["F1", "F2", "AF"]:
            rgb = f_color(maps, valid, params, code)
            np.testing.assert_equal(rgb[~valid], 0)
            self.assertLess(rgb[valid].std(), original[valid].std())
