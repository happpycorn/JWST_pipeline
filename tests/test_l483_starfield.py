"""Synthetic checks for the L483 star field. No observations are read."""

import shutil
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import l483_starfield as sf  # noqa: E402
from n159 import stars  # noqa: E402


class CatalogTest(unittest.TestCase):
    def test_amplitude_matches_n159(self):
        rng = np.random.default_rng(1)
        core = rng.uniform(-50, 9e4, (6, 40)).astype("f4")
        wing = rng.uniform(-1, 3000, (6, 40)).astype("f4")
        pos = np.c_[np.arange(40.0), np.arange(40.0)]
        reference = stars.catalog({"pos": pos, "core": core.T, "wing": wing.T})
        f, t = sf.amplitude(core, wing, stars.SCALE)
        np.testing.assert_allclose(f, reference[:, 2], rtol=1e-6)
        np.testing.assert_allclose(t, reference[:, 3], atol=1e-6)

    def test_soften_keeps_order(self):
        t = np.linspace(-0.9, 0.9, 31)
        s = sf.soften(t)
        self.assertTrue((np.diff(s) > 0).all())
        self.assertLess(s[-1], t[-1])

    def test_measure_recovers_flux_on_a_background(self):
        r = sf.radius(sf.HALF)
        p = np.exp(-(r**2) / 4)
        p = (p / p[r < 4].sum()).astype("f4")
        im = np.full((160, 160), 7.0, "f4")
        im[40:121, 40:121] += 30 * p
        core, wing, corr, cover = sf.measure(im, p, np.array([80.0]), np.array([80.0]))
        expected = 30 * (p * np.clip(4 - r, 0, 1)).sum() * sf.UNIT
        self.assertAlmostEqual(core[0] / expected, 1, delta=0.01)
        self.assertAlmostEqual(wing[0], 0, delta=0.05)
        self.assertGreater(corr[0], 0.99)
        self.assertEqual(cover[0], 1)

    def test_clipped_star_is_fitted_from_its_wings(self):
        r = sf.radius(sf.HALF)
        p = (1 + (r / 2) ** 2) ** -1.5
        p = p / p[r < 4].sum()
        t = 500 * p + 3
        t[r < 7] = np.nan
        hole = sf.nd.distance_transform_edt(np.isfinite(t))
        # The transform is zero inside gaps, so pixels next to them are dropped too.
        self.assertAlmostEqual(sf.outer_fit(t, p, r, hole) / 500, 1, delta=1e-3)

    def test_missing_band_takes_field_colour(self):
        core = np.tile(sf.SCALE[:, None] * 100, (1, 2))
        measured = np.ones((6, 2), bool)
        measured[3:, 1] = False
        core[3:, 1] = np.nan
        out, _ = sf.impute(core, np.zeros_like(core), measured)
        np.testing.assert_allclose(out[:, 1], out[:, 0])


@unittest.skipUnless(shutil.which("g++"), "C++ compiler needed")
class RenderTest(unittest.TestCase):
    def test_n159_angle_reproduces_n159(self):
        p = np.array([[90.3, 70.6, 280000.0, 0.4], [30.0, 150.2, 900.0, -0.2]])
        rng = np.random.default_rng(3)
        t = rng.normal(0, 0.01, (240, 300)).astype("f4")
        e = np.linspace(0.6, 0, 300).astype("f4")
        box = (0, 0, 200, 180)
        old = stars.render(p, t, e, box, threads=2)
        new = sf.render(p, t, e, 29.15, box, threads=2)
        np.testing.assert_allclose(new, old, rtol=2e-3, atol=2e-3)

    def test_spikes_follow_the_requested_angle(self):
        p = np.array([[200.0, 200.0, 3e5, 0.0]])
        z = np.zeros((240, 300), "f4"), np.zeros(300, "f4")
        im = sf.render(p, *z, -58.15, (0, 0, 401, 401), threads=2)[..., 0]
        for angle, strong in ((1.85, 1), (61.85, 1), (121.85, 1), (91.85, 0.105), (31.85, 0)):
            a = np.deg2rad(angle)  # counter-clockwise on a top-down canvas
            v = sf.nd.map_coordinates(im, [[200 - 150 * np.sin(a)], [200 + 150 * np.cos(a)]], order=1)[0]
            if strong == 1:
                main = v
            self.assertAlmostEqual(v / main, strong, delta=0.06)


if __name__ == "__main__":
    unittest.main()
