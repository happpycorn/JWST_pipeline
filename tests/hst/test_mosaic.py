import unittest

import numpy as np

from targets import _ic2163_hst as target
from telescopes.hst.align import solve
from telescopes.hst.combine import match, rim_profile
from telescopes.hst.grid import compose
from telescopes.hst.psf import X, Y, adjust, calibrate, fit


class GridTest(unittest.TestCase):
    def test_wcs_matches_the_affine_map(self):
        p = target.WIDE.turn
        old = np.array([[0, 0], [2530, 1005], [5039, 2219]], float)
        sky = target.GRID.wcs().all_pix2world(old, 0)
        new = target.WIDE.wcs().all_world2pix(sky, 0)
        np.testing.assert_allclose(new, old @ p[:, :2].T + p[:, 2], atol=1e-6)
        self.assertEqual(target.WIDE.wcs().array_shape, target.SHAPE)

    def test_center_and_scale(self):
        p = target.WIDE.turn
        middle = p[:, :2] @ np.array(target.CENTER) + p[:, 2]
        np.testing.assert_allclose(middle, (np.array(target.SHAPE[::-1]) - 1) / 2)
        self.assertAlmostEqual(np.linalg.det(p[:, :2]), 1)

    def test_compose_applies_the_inner_map_first(self):
        p = target.WIDE.turn
        inner = np.array([[1, 0.01, 3], [-0.01, 1, -2]])
        x = np.array([120.0, 75.0])
        want = p[:, :2] @ (inner[:, :2] @ x + inner[:, 2]) + p[:, 2]
        got = compose(p, inner)
        np.testing.assert_allclose(got[:, :2] @ x + got[:, 2], want)


class MosaicTest(unittest.TestCase):
    def test_exposure_inventory(self):
        index = target.group_rows()
        self.assertEqual(len(index), 25)
        self.assertEqual(sum(map(len, index.values())), 73)
        used = [len(v) for k, v in index.items() if target.TRAILED not in k]
        self.assertEqual(sum(used), 69)
        self.assertEqual(len(index["F814W_13787"]), 1)

    def test_shift(self):
        catalog = np.random.default_rng(1).uniform(1, 1050, (150, 2))
        delta = np.array([13.6, -7.4])
        solution = solve(catalog, catalog + delta)
        np.testing.assert_allclose(np.array(solution["matrix"])[:, 2], delta, atol=1.0e-4)
        self.assertLess(solution["held_median"], 1.0e-4)

    def test_signed_psf_support(self):
        a = np.full((65, 73), -3.2, "f4")
        a[7:12, 6:15] = np.nan
        c = np.ones_like(a)
        c[:2, :] = 0
        result = match(a, c, 1.6)
        self.assertTrue(np.array_equal(np.isfinite(result), np.isfinite(a) & (c > 0)))
        np.testing.assert_allclose(result[np.isfinite(result)], -3.2, atol=2.0e-6)

    def test_unconfirmed_edge(self):
        _, bias = rim_profile([[1, -0.4, -0.5, 30], [3, -0.6, -0.1, 31], [5, -0.1, 0.2, 33]])
        self.assertEqual(bias, [-0.4, 0, 0, 0])


class WidthTest(unittest.TestCase):
    def test_ellipse_with_plane(self):
        a = 3 + 0.2 * X - 0.1 * Y
        a += 40 * np.exp(-0.5 * ((X - 0.3) ** 2 / 1.8**2 + (Y + 0.5) ** 2 / 1.5**2))
        a += np.random.default_rng(23).normal(0, 0.03, len(a))
        z = fit(a)
        self.assertAlmostEqual(z[0], 0.05 * 2.355 * np.sqrt(1.8 * 1.5), places=3)
        self.assertAlmostEqual(z[1], 1.5 / 1.8, places=2)

    def test_training_uses_even_objects_only(self):
        d = {"UVIS-WF": [[k, 0, 0, 0.24, 0.22] for k in range(25)]}
        z = calibrate(d)
        for row in d["UVIS-WF"][1::2]:
            row[3] = 0.13
        self.assertEqual(z, calibrate(d))
        name = "F555W_16239_1"
        est = {name: (2.0, 40), "F814W_16239_1": (2.0, 40)}
        adjust(est, "F555W", z, target.family)
        self.assertGreater(est[name][0], 2.0)
        self.assertEqual(est["F814W_16239_1"][0], 2.0)
