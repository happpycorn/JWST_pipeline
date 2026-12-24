import unittest

import numpy as np

from scripts.ic2163_components import STARLIGHT, dust, matched, optical, optical3

ANCHORS = np.array([[0.16, 0.25, 0.28, 0.31], [0.03, 0.10, 0.23, 0.64]])


class TestComponents(unittest.TestCase):
    def test_known_mixture_is_recovered_with_and_without_blue(self):
        c = np.array([[[1.0, 0.0, 2.0]], [[0.5, 3.0, 0.2]]])
        x = np.tensordot(ANCHORS.T, c, 1)
        x[:2, 0, 2] = np.nan
        np.testing.assert_allclose(optical(x, ANCHORS), c, atol=1e-5)

    def test_components_stay_nonnegative(self):
        x = np.array([0.0, 0.02, 0.2, 1.0]).reshape(4, 1, 1)
        self.assertGreaterEqual(optical(x, ANCHORS).min(), 0)

    def test_third_anchor_separates_reddened_light(self):
        a = np.vstack([ANCHORS[0], [0.06, 0.19, 0.29, 0.46], ANCHORS[1]])
        c = np.eye(3)[:, None, :] * 5
        x = np.tensordot(a.T, c, 1)
        out = optical3(x, a)
        np.testing.assert_array_equal(out[:, 0].argmax(0), [0, 1, 2])
        np.testing.assert_allclose(np.tensordot(a.T, out, 1), x, rtol=0.1)

    def test_typical_dust_leaves_no_excess_and_sign_survives(self):
        d = np.linspace(1, 9, 50)[None]
        old = np.full_like(d, 2.0)
        x = np.zeros((7, 1, 50))
        for i, (b, k) in enumerate(zip(STARLIGHT, (1.0, 1.5, 0.6))):
            x[4 + i] = k * d + STARLIGHT[b] * old
        x[6, 0, 3] -= 0.4
        x[6, 0, 7] += 0.4
        main, extra, _, color = dust(x, old, np.ones((1, 50), bool), np.array([1.5, 0.6]))
        np.testing.assert_allclose(main, d, atol=1e-6)
        self.assertAlmostEqual(extra[0, 3], -0.4)
        self.assertAlmostEqual(extra[0, 7], 0.4)
        self.assertAlmostEqual(extra[0, 20], 0)

    def test_open_gaps_are_not_invented(self):
        a = np.ones((200, 200), "f4")
        a[:80] = np.nan
        a[150:153, 100:103] = np.nan
        z = matched(a, 4)
        self.assertTrue(np.isnan(z[:30]).all())
        self.assertTrue(np.isfinite(z[60:]).all())


if __name__ == "__main__":
    unittest.main()
