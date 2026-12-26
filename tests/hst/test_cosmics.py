import unittest

import numpy as np

from telescopes.hst.cosmics import compact, guard, hits, impossible, noise


def star(shape, y, x, flux):
    v, u = np.indices(shape)
    return flux * np.exp(-((v - y) ** 2 + (u - x) ** 2) / (2 * 1.8**2))


class TestExposureComparison(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        shape = (200, 200)
        self.sky = star(shape, 60, 60, 3.0) + star(shape, 140, 50, 40.0)
        self.a, self.b = ((self.sky + rng.normal(0, 0.05, shape)).astype("f4") for _ in range(2))

    def maps(self, a):
        z = compact(a)
        return z, noise(z)

    def test_only_the_unmatched_peak_is_masked(self):
        a = self.a.copy()
        a[100:102, 150:153] += 4
        mask = hits(*self.maps(a), [self.maps(self.b)])
        self.assertTrue(mask[100:102, 150:153].all())
        self.assertFalse(mask[50:70, 50:70].any())
        self.assertFalse(mask[125:155, 35:65].any())
        self.assertLess(mask.sum(), 150)

    def test_spikes_of_a_bright_star_are_left_alone(self):
        a = (self.a + star(self.a.shape, 100, 100, 900.0)).astype("f4")
        mask = np.zeros(a.shape, bool)
        mask[95:140, 104:110] = True
        mask[60:65, 120:125] = True
        out = guard(mask, [self.maps(a)])
        self.assertFalse(out[95:140, 104:110].any())
        self.assertTrue(out[60:65, 120:125].all())

    def test_color_limit_spares_the_hottest_stars(self):
        a = self.a.copy()
        a[100:102, 150:152] += 4
        blue = compact((0.25 * self.sky).astype("f4"))
        mask = impossible(*self.maps(a), blue)
        self.assertTrue(mask[100:102, 150:152].all())
        self.assertFalse(mask[50:70, 50:70].any())
        self.assertFalse(mask[130:150, 40:60].any())

    def test_no_reference_means_no_change(self):
        a = self.a.copy()
        a[100, 150] += 9
        gap = np.full_like(a, np.nan)
        self.assertFalse(hits(*self.maps(a), [self.maps(gap)]).any())
