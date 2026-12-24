import unittest

import numpy as np

from scripts.ic2163_wallpaper import LUMA, MOODS, detail, hue, paint, scale, tone


class WallpaperTest(unittest.TestCase):
    def test_color_keeps_luminance_and_range(self):
        rng = np.random.default_rng(1)
        w = rng.gamma(1.0, 0.7, (4, 60, 80)).astype("f4")
        sky, ref, top = scale(w)
        y = w.sum(0)
        f = tone(y, sky, ref, top)
        for colors in MOODS.values():
            out = paint(f, hue(w, colors), y, sky, ref)
            self.assertTrue(np.isfinite(out).all())
            np.testing.assert_allclose(out @ LUMA, f, atol=1e-3)

    def test_flat_light_has_no_detail_and_gaps_are_neutral(self):
        a = np.full((80, 80), 3.0, "f4")
        a[20:60, 20:60] = np.nan
        np.testing.assert_allclose(detail(a, 0.21, 0.1), 1, atol=1e-4)

    def test_detail_restores_a_point_source(self):
        a = np.ones((81, 81), "f4")
        a[40, 40] = 5
        r = detail(a, 0.21, 0.01)
        self.assertGreater(r[40, 40], 3)
        self.assertLess(r[40, 44], 1)


if __name__ == "__main__":
    unittest.main()
