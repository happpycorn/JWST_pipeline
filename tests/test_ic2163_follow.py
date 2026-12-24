import unittest

import numpy as np

from scripts.ic2163_follow import MIR, SETTINGS, brightness, coordinates

PARAMS = {
    "settings": {"gain": 0.65, "exponent": 1.83},
    "ramps": [None] * 5 + [["F", "", [0, 0.69, 0.98, 0.6]]],
}


def scene(level, ratio=0.6, share=0.9):
    shape = level.shape
    bands = {k: level.astype("f4") * g for k, g in zip(MIR, (1, 1.4, ratio))}
    maps = np.stack([np.full(shape, v, "f4") for v in (0.6, 0.3, share, 1)], 2)
    return maps, np.ones(shape, bool), bands


def position(level, **kw):
    maps, valid, bands = scene(level, **kw)
    glow, _ = brightness(bands, valid)
    return coordinates(maps, valid, bands, glow, SETTINGS["S1"], PARAMS)[0]


class TestFollow(unittest.TestCase):
    def test_ridge_is_warmer_than_its_surroundings(self):
        level = np.full((120, 180), 5.0)
        level[:, 88:92] = 15
        t = position(level)
        self.assertGreater(t[60, 90], t[60, 60] + 0.03)

    def test_small_ratio_change_leaves_faint_dust_alone(self):
        level = np.full((120, 180), 5.0)
        a, b = (position(level, ratio=r)[60, 90] for r in (0.54, 0.60))
        self.assertAlmostEqual(float(a), float(b), places=5)

    def test_rule_does_not_depend_on_position(self):
        level = np.full((160, 260), 5.0)
        level[75:80, 60:65] = level[75:80, 190:195] = 20
        t = position(level)
        np.testing.assert_allclose(t[60:95, 45:80], t[60:95, 175:210], atol=1e-5)

    def test_invalid_pixels_stay_empty(self):
        maps, valid, bands = scene(np.full((60, 90), 5.0))
        valid[20:30, 20:30] = False
        glow, _ = brightness(bands, valid)
        t, sat = coordinates(maps, valid, bands, glow, SETTINGS["S2"], PARAMS)
        self.assertTrue(np.isfinite(t).all() and np.isfinite(sat).all())
        self.assertFalse(t[~valid].any() or sat[~valid].any())


if __name__ == "__main__":
    unittest.main()
