import unittest

import numpy as np

from scripts import ic2163_deconv_miri as d

N = 241
PICK = dict(steps=3, inner=8, outer=12, level=6.0)


def airy_like():
    """Core plus a first ring and a weak wing, close to F770W."""
    r = d.radius()
    p = np.exp(-0.5 * (r / 2.35) ** 2) + 0.02 * np.exp(-0.5 * ((r - 7) / 2.0) ** 2)
    p += 3e-4 / (1 + (r / 10) ** 2)
    p *= d.taper(r, 50, 60)
    return (p / p.sum()).astype("f4")


def spread(a, psf):
    return d.cv2.filter2D(a.astype("f4"), -1, psf, borderType=d.cv2.BORDER_REFLECT_101)


def half_width(line):
    fine = np.interp(np.arange(0, len(line), 0.02), np.arange(len(line)), line)
    return (fine > fine.max() / 2).sum() * 0.02


class DeconvMiriTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(5)
        cls.psf = airy_like()
        cls.sky = d.gauss(rng.normal(size=(N, N)).astype("f4"), 1.0)
        cls.sky *= 0.02 / cls.sky.std()
        cls.s = d.noise(np.pad(cls.sky, ((0, 80), (0, 80)), "reflect"))[0]
        cls.r = d.radius(N // 2)

    def run_on(self, a):
        return d.deconvolve(a.astype("f4"), self.psf, self.s, **PICK)

    def source(self, flux, y=120, x=120):
        a = np.zeros((N, N), "f4")
        a[y, x] = flux
        return spread(a, self.psf)

    def test_star_is_narrower_and_keeps_flux_without_a_dark_ring(self):
        for level in (0.0, 5.0):
            star = self.source(300)
            out = self.run_on(star + self.sky + level) - self.run_on(self.sky + level)
            self.assertLess(half_width(out[120]), 0.95 * half_width(star[120]))
            near = self.r < 20
            self.assertAlmostEqual(out[near].sum() / star[near].sum(), 1, delta=0.03)
            ring = [out[(self.r >= k) & (self.r < k + 1)].mean() for k in range(3, 25)]
            self.assertGreater(min(ring), -0.03 * out.max())

    def test_filament_gets_narrower_and_keeps_flux(self):
        a = np.zeros((N, N), "f4")
        a[:, 120] = 2
        line = spread(a, self.psf)
        out = self.run_on(line + self.sky + 1) - self.run_on(self.sky + 1)
        before, after = (z[60:180].mean(0) for z in (line, out))
        self.assertLess(half_width(after), 0.95 * half_width(before))
        self.assertAlmostEqual(after[90:151].sum() / before[90:151].sum(), 1, delta=0.03)

    def test_empty_noise_and_negative_level_stay(self):
        for level in (0.0, -0.3):
            out = self.run_on(self.sky + level)
            self.assertAlmostEqual(float(out.mean()), float((self.sky + level).mean()), delta=2e-3)
            self.assertLess(out.std(), 1.15 * self.sky.std())

    def test_missing_pixels_stay_missing_and_do_not_leak(self):
        a = self.source(300, x=60) + self.sky
        a[:, 200:] = np.nan
        a[30:36, 40:46] = np.nan
        out = self.run_on(a)
        np.testing.assert_array_equal(np.isfinite(out), np.isfinite(a))
        self.assertLess(np.nanmax(abs(out - a)[:, 190:200]), 6 * self.sky.std())

    def test_crop_matches_the_full_frame(self):
        rng = np.random.default_rng(1)
        a = np.zeros((N, N), "f4")
        a[rng.integers(0, N, 60), rng.integers(0, N, 60)] = rng.uniform(5, 200, 60)
        a = spread(a, self.psf) + self.sky
        full, part = self.run_on(a), self.run_on(a[:, :200])
        np.testing.assert_allclose(part[:, :139], full[:, :139], atol=0.05 * self.s)

    def test_linear_kernels(self):
        goal = d.target(self.psf, 0.22, 8, 12)
        self.assertAlmostEqual(float(goal.sum()), 1, places=5)
        self.assertAlmostEqual(float(d.kernel(self.psf, goal, 3e-4).sum()), 0, places=5)
        psf = d.bell(0.38).astype("f4")
        a = np.zeros((N, N), "f4")
        a[120, 120] = 100
        out = d.match(spread(a, psf), psf, 0.60)
        self.assertAlmostEqual(half_width(out[120]) * d.PIXEL, 0.60, delta=0.02)
        self.assertAlmostEqual(float(out.sum()), 100, delta=2)


if __name__ == "__main__":
    unittest.main()
