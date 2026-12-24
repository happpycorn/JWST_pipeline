import unittest

import numpy as np
from scipy.optimize import nnls as reference

from scripts.ic2163_unmix import anchored, nnls, project


class TestIC2163(unittest.TestCase):
    def test_signed_active_sets(self):
        rng = np.random.default_rng(13029)
        b = rng.random((5, 7))
        data = rng.normal(size=(65, 7))
        data[0] = -1
        result = nnls(data, b)
        np.testing.assert_allclose(
            result, [reference(b.T, x)[0] for x in data], atol=1e-9
        )
        self.assertFalse(result[0].any())

    def test_separate_templates(self):
        rng = np.random.default_rng(2163)
        b = anchored(rng.random((5000, 7)), True)
        np.testing.assert_allclose(b.sum(1), 1)
        self.assertFalse(b[:3, 4:].any() or b[3:, :4].any())
        coef = rng.random((32, 5))
        x = coef @ b
        np.testing.assert_allclose(project(x, b, "split5"), coef, atol=1e-8)
        reg = project(x, b, "split5_reg")
        np.testing.assert_allclose(reg[:, 3:], coef[:, 3:], atol=1e-8)
        self.assertTrue((reg >= 0).all())
        empty = x.copy()
        empty[:, :4] = -1
        projected = project(empty, b, "split5_reg")
        self.assertFalse(projected[:, :3].any())
        np.testing.assert_allclose(projected[:, 3:], coef[:, 3:], atol=1e-8)
