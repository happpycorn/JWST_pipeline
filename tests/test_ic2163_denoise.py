import stat
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts import ic2163_denoise as d


class DenoiseTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.weight = np.full((480, 480), 100.0, "f4")
        self.weight[:, 240:] = 6.25
        self.noise = d.gauss(rng.normal(size=self.weight.shape).astype("f4"), 1.2)
        self.noise /= self.noise.std() * np.sqrt(self.weight)
        self.left = np.s_[60:420, 60:180]
        self.right = np.s_[60:420, 300:420]

    def test_starlet_is_exact_and_signed(self):
        a = self.noise - 2
        planes, rest = d.starlet(a)
        np.testing.assert_allclose(sum(planes) + rest, a, atol=1e-5)

    def test_unit_scaling_reverses(self):
        a = np.array([[-3.0, 0.0], [0.25, 4000.0]], "f4")
        unit, lo, span = d.to_unit(a)
        self.assertTrue(unit.min() > 0 and unit.max() < 1)
        np.testing.assert_allclose(unit * span + lo, a, atol=1e-3)

    def test_strength_follows_weight(self):
        maps, _ = d.noise_maps(self.noise - 0.7, self.weight)
        self.assertGreater(np.median(maps[0][self.right]), 3 * np.median(maps[0][self.left]))
        level = float(np.median(maps[0][self.left]))
        z = d.multiscale(self.noise - 0.7, maps, 0.12, level)
        before = [d.high(self.noise, s) for s in (self.left, self.right)]
        after = [d.high(z, s) for s in (self.left, self.right)]
        self.assertGreater(after[0], 0.85 * before[0])
        self.assertLess(after[1], 0.45 * before[1])
        self.assertAlmostEqual(float(z.mean()), float(self.noise.mean() - 0.7), delta=2e-3)

    def test_bright_source_survives(self):
        a = self.noise.copy()
        yy, xx = np.mgrid[:480, :480]
        a += 20 * d.psf(yy - 200, xx - 360).astype("f4")
        maps, _ = d.noise_maps(a, self.weight)
        z = d.multiscale(a, maps)
        cut = np.s_[193:208, 353:368]
        self.assertAlmostEqual(d.aperture(z[cut]) / d.aperture(a[cut]), 1, delta=0.03)
        self.assertAlmostEqual(d.fit(z[cut])[0], 4.2, delta=0.15)

    def test_mesh_finds_only_the_two_pixel_pattern(self):
        yy, xx = np.mgrid[:120, :120]
        star = 30 * d.psf(yy - 60, xx - 60).astype("f4")
        pattern = 0.4 * (-1.0) ** (xx + yy)
        found = d.mesh((star + pattern).astype("f4"))
        np.testing.assert_allclose(found[20:-20, 20:-20], pattern[20:-20, 20:-20], atol=0.02)

    def test_blend_leaves_quiet_pixels(self):
        maps, _ = d.noise_maps(self.noise, self.weight)
        level = 1.3 * float(np.median(maps[0][self.left]))
        z = d.blend(self.noise, np.zeros_like(self.noise), maps, level)
        np.testing.assert_allclose(z[self.left], self.noise[self.left], atol=0.03)
        self.assertLess(z[self.right].std(), 0.5 * self.noise[self.right].std())

    def test_fill_keeps_observed_pixels(self):
        a = np.full((60, 60), -0.4, "f4")
        a[20:24, 30:33] = np.nan
        z, ok = d.fill(a)
        self.assertEqual(int((~ok).sum()), 12)
        np.testing.assert_allclose(z, -0.4, atol=1e-5)

    def test_graxpert_wrapper_round_trip(self):
        with tempfile.TemporaryDirectory() as t:
            run = Path(t) / "fake.sh"
            run.write_text(
                "#!/bin/bash\n"
                'while [ $# -gt 1 ]; do [ "$1" = -output ] && o=$2; shift; done\n'
                'cp "$1" "$(dirname "$1")/$o.fits"\n'
            )
            run.chmod(run.stat().st_mode | stat.S_IXUSR)
            a = self.noise - 3
            z = d.graxpert(a, Path(t), "x", str(run))
            np.testing.assert_allclose(z, a, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
