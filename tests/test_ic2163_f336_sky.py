import unittest
from unittest import mock

import numpy as np

from scripts import ic2163_f336_sky as sky


def scene(seed=3):
    """Two pointings of tilted chips over one smooth sky, with known terms."""
    rng = np.random.default_rng(seed)
    y, x = np.indices(sky.GRID).astype("f4")
    uv, f5 = 1.5 + np.sin(x / 17) + np.cos(y / 13), 0.2 + 0.1 * np.sin(x / 9 + y / 21)
    d = {"uv": uv, "f5": f5, "clean": np.ones(sky.GRID, bool)}
    form = np.array([-0.08, -0.12, 0.03])
    for i, k in enumerate(sky.WF):
        cx, cy = 40 + 45 * (i % 4), 40 + 28 * (i // 4)
        u, v = (x - cx) / 38, (y - cy) / 38
        pos = np.stack([v, -u] if i % 2 else [u, v])
        d[k + "_uv"] = pos.astype("f4")
        z = 0.02 * uv + 0.2 * f5 + sky.shape(k, pos) @ form
        z += rng.normal(0, 0.08, sky.GRID)
        d[k] = np.where(abs(pos).max(0) < 1, z, np.nan)
    return d, form


class SkyTest(unittest.TestCase):
    def test_recovers_terms_and_ignores_missing_level(self):
        d, form = scene()
        _, got, level = sky.fit(d)
        np.testing.assert_allclose(got, form, atol=0.02)
        self.assertLess(max(map(abs, level.values())), 0.03)

    def test_plane_belongs_to_one_chip(self):
        pos = np.stack([np.full((2, 2), 0.5), np.full((2, 2), -0.25)])
        self.assertTrue((sky.shape("02_3", pos)[..., 1:] == 0).all())
        np.testing.assert_allclose(sky.shape(sky.TILTED, pos)[0, 0, 1:], [0.5, -0.25])

    def test_pairs_need_both_chips(self):
        d, _ = scene()
        for a, b, ok in sky.pairs(d, np.ones(sky.GRID, bool)):
            self.assertTrue(np.isfinite(d[a][ok] + d[b][ok]).all())

    def test_field_is_a_weighted_mean_and_zero_outside(self):
        d = {k + "_uv": np.zeros((2, *sky.GRID), "f4") for k in sky.WF}
        level = {k: 0.0 for k in sky.WF} | {"01_2": 0.3, "02_2": -0.1}
        sl = np.s_[100:300, 200:500]
        w = np.ones((200, 300), "f4")
        rows = [("01_2", sl, 3 * w), ("02_2", sl, w)]
        with mock.patch.object(sky, "weights", return_value=rows):
            cor, den, _ = sky.field(d, None, None, np.zeros(3), level)
        np.testing.assert_allclose(cor[sl], 0.2, atol=1e-6)
        self.assertEqual(float(abs(cor[den == 0]).max()), 0)


if __name__ == "__main__":
    unittest.main()
