import unittest

import numpy as np

from targets._ic2163_hst import FIELD
from telescopes.hst.background import smooth
from telescopes.hst.borders import residuals, train


class BackgroundTest(unittest.TestCase):
    def test_holdout_grid(self):
        y, x = np.indices((111, 252))
        u, v = FIELD.offsets()
        want = ((x // 15 + 2 * (y // 15)) % 5) == 0
        np.testing.assert_array_equal(FIELD.test()[FIELD.inner], want)
        np.testing.assert_array_equal(u[FIELD.inner], x - 125.5)
        np.testing.assert_array_equal(v[FIELD.inner], y - 55)

    def test_negative_sky_and_absent_data(self):
        a = np.full((90, 90), -0.31)
        a[:, :25] = np.nan
        z = smooth(a)
        self.assertTrue(np.all(np.isnan(z[:, 0:23])))
        np.testing.assert_allclose(z[10:80, 35:80], -0.31, atol=1e-6)


class BorderTest(unittest.TestCase):
    def test_linear_gradient_is_no_step(self):
        a = np.tile(1 + np.arange(97) * 0.03, (48, 1))
        blocks = [(np.s_[:, :], {"test": False})]
        r = next(iter(residuals(a, blocks, False)))
        np.testing.assert_allclose(r[12:85], 0, atol=1e-7)
        self.assertFalse(list(residuals(a, blocks, True)))

    def test_held_out_strips_do_not_train(self):
        same = {"step": 1.0, "near": 1.0, "response": 1.0, "noise_in": 0.5, "noise_out": 0.5}
        data = [
            {"x": i + 4, "y": i + 4, "axis": axis, "sign": sign, "test": i % 2 == 0, **same}
            for axis in (0, 1)
            for sign in (-1, 1)
            for i in range(8)
        ]
        faces = train(data)
        for item in data:
            if item["test"]:
                item["step"] = -10
        self.assertEqual(train(data), faces)
