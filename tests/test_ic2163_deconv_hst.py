import unittest

import numpy as np

from scripts.ic2163_deconv_hst import (
    K,
    R,
    common_strength,
    design,
    fwhm,
    natural,
    radii,
    restore,
    restored_psf,
    round_psf,
    saturated,
    star_care,
    updated_maps,
)
from scripts.ic2163_denoise import gauss, noise_maps


def star(width, wing=0.12):
    r = radii(R)
    p = np.exp(-4 * np.log(2) * (r / width) ** 2) / width**2
    q = np.exp(-4 * np.log(2) * (r / 11) ** 2) / 121
    return round_psf((1 - wing) * p / p.sum() + wing * q / q.sum())


class Deconvolution(unittest.TestCase):
    def test_kernels_bring_two_widths_to_one_target_without_deep_rings(self):
        out = []
        for width in (3.9, 4.1):
            psf = star(width)
            k = design(psf)
            self.assertAlmostEqual(k.sum(), 0, places=10)
            z = restored_psf(psf, k)
            self.assertLess(fwhm(z), 0.92 * fwhm(psf))
            self.assertGreater(z.min() / z.max(), -0.01)
            out.append(fwhm(z))
        self.assertLess(abs(out[0] - out[1]), 0.6 * (fwhm(star(4.1)) - fwhm(star(3.9))))

    def test_restore_keeps_flux_constant_light_and_gaps(self):
        psf = star(4.0)
        a = np.full((160, 160), -0.5, "f4")
        a[60 - R : 61 + R, 60 - R : 61 + R] += (100 * psf).astype("f4")
        a[100:140, 100:140] = np.nan
        out = restore(a, design(psf), np.ones(a.shape, "f4"))
        np.testing.assert_array_equal(np.isfinite(a), np.isfinite(out))
        np.testing.assert_allclose(out[5:15, 100:150], -0.5, atol=1e-5)
        box = np.s_[60 - R - K : 61 + R + K, 60 - R - K : 61 + R + K]
        np.testing.assert_allclose((out[box] + 0.5).sum(), 100, rtol=0.01)
        self.assertGreater(out[60, 60], 1.2 * a[60, 60])

    def test_strength_is_shared_and_zero_where_told(self):
        rng = np.random.default_rng(1)
        a = rng.normal(0, 0.1, (300, 300)).astype("f4")
        b = a.copy()
        b[:, :40] = np.nan
        w = np.full(a.shape, 100, "f4")
        mask = np.zeros(a.shape, "u1")
        mask[200:220, 200:220] = 1
        s = common_strength([a, b], [w, np.where(np.isfinite(b), w, 0)], mask)
        self.assertEqual(s[:, :40].max(), 0)
        self.assertEqual(s[200:220, 200:220].max(), 0)
        self.assertGreater(s[100, 150], 0.999)
        # The mask edge must not make a step.
        self.assertLess(np.abs(np.diff(s, axis=1)).max(), 0.2)

    def test_narrow_and_very_bright_stars_get_less(self):
        rng = np.random.default_rng(3)
        a = 1 + gauss(rng.normal(0, 0.05, (400, 400)).astype("f4"), 1.2)
        r = lambda y, x: np.hypot(*(np.mgrid[:400, :400] - np.array([[[y]], [[x]]])))  # noqa: E731
        for y, x, w, p in ((80, 80, 4.0, 12), (80, 300, 3.2, 12), (300, 80, 4.0, 3000)):
            a += (p * np.exp(-4 * np.log(2) * (r(y, x) / w) ** 2)).astype("f4")
        weight = np.full(a.shape, 2500, "f4")
        s = star_care(a, weight, np.ones(a.shape, bool), 0.2)
        self.assertGreater(s[80, 80], 0.95)
        self.assertLess(s[80, 300], 0.1)
        self.assertLess(s[300, 80], 0.01)
        self.assertEqual(s[200, 200], 1)

    def test_only_clipped_stars_are_masked(self):
        r = np.hypot(*(np.mgrid[:240, :240] - np.array([[[60]], [[60]]])))
        a = 900 * np.exp(-4 * np.log(2) * (r / 4.1) ** 2)
        a += np.minimum(9000 * np.exp(-4 * np.log(2) * (np.roll(r, (120, 120), (0, 1)) / 4.1) ** 2), 800)
        m = saturated(a.astype("f4"))
        self.assertEqual(m[60, 60], 0)
        self.assertEqual(m[180, 180], 1)

    def test_noise_maps_follow_the_restoration(self):
        rng = np.random.default_rng(2)
        a = gauss(rng.normal(size=(480, 480)).astype("f4"), 1.2)
        w = np.full(a.shape, 100, "f4")
        maps, _ = noise_maps(a, w)
        b = restore(a, design(star(4.0)), np.ones(a.shape, "f4"))
        fresh, _ = noise_maps(b, w)
        for x, y in zip(updated_maps(a, b, maps)[:4], fresh):
            self.assertAlmostEqual(float(np.median(x) / np.median(y)), 1, delta=0.1)

    def test_ring_floor_spares_dark_lanes(self):
        a = np.full((200, 200), 10, "f4")
        a[:100] += (200 * np.exp(-4 * np.log(2) * (np.hypot(*(np.mgrid[:100, :200] - 50)) / 3.5) ** 2)).astype("f4")
        x = np.arange(200)
        a[120:180] -= (5 * np.exp(-(((x - 100) / 3.0) ** 2))).astype("f4")
        k, one = design(star(4.1)), np.ones(a.shape, "f4")
        noise = np.full(a.shape, 0.03, "f4")
        free, held = restore(a, k, one), restore(a, k, one, noise)
        self.assertLess(free[:100].min(), 8)
        self.assertGreater(held[:100].min(), 9)
        np.testing.assert_allclose(held[130:170, 100], free[130:170, 100], atol=1e-3)
        self.assertLess(held[150, 100], a[150, 100] - 0.5)

    def test_kept_grain_loses_the_gain(self):
        rng = np.random.default_rng(4)
        a = gauss(rng.normal(size=(300, 300)).astype("f4"), 1.2)
        k = design(star(4.0))
        b = restore(a, k, np.ones(a.shape, "f4"))
        self.assertGreater(b.std(), 1.2 * a.std())
        self.assertAlmostEqual(float(natural(b, k).std() / a.std()), 1, delta=0.05)
        # Grain that was never sharpened must pass unchanged.
        np.testing.assert_array_equal(natural(a, k, np.zeros(a.shape, "f4")), a)


if __name__ == "__main__":
    unittest.main()
