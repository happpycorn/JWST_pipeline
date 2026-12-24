import unittest

import cv2
import numpy as np

from scripts import ic2163_full as full
from scripts import ic2163_wallpaper as wp


class FullTest(unittest.TestCase):
    def scene(self):
        w = np.full((4, 128, 160), 0.5, "f4")
        star, dust = np.full((256, 320), 1.5, "f4"), np.full((256, 320), 0.5, "f4")
        return w, star, dust

    def test_even_scene_matches_the_smooth_hue(self):
        w, star, dust = self.scene()
        fine = wp.fine_hue(w, star, dust, wp.MOODS["gold"])
        np.testing.assert_allclose(fine[128, 160], wp.hue(w, wp.MOODS["gold"])[64, 80], atol=2e-3)
        np.testing.assert_allclose(fine @ wp.LUMA, 0, atol=2e-3)

    def test_filaments_and_lanes_turn_warm(self):
        w, star, dust = self.scene()
        dust[100:104] *= 3
        star[180:186] *= 0.4
        d = wp.fine_hue(w, star, dust, wp.MOODS["gold"])
        warm = d[..., 0] - d[..., 2]
        self.assertGreater(warm[102, 160], warm[30, 160] + 0.1)
        self.assertGreater(warm[183, 160], warm[30, 160] + 0.1)
        self.assertTrue(np.isfinite(d).all())

    def test_dimmer_keeps_hue(self):
        a = np.full((4, 4, 3), (40000, 30000, 20000), "uint16")
        b = full.dimmer(a)
        x, y = (wp.linear(z[0, 0] / 65535) for z in (a, b))
        self.assertLess(y.sum(), 0.9 * x.sum())
        np.testing.assert_allclose(y / y.sum(), x / x.sum(), atol=1e-3)

    def test_only_bright_knots_are_tamed(self):
        z = np.full((200, 200), 1.0, "f4")
        z[80:120, 80:120] = 40
        out = full.tame(z)
        self.assertGreater(out[5, 5], 0.97)
        self.assertLess(out[100, 100], 0.4 * 40)

    def test_faint_light_fades_smoothly_and_keeps_compact_sources(self):
        rng = np.random.default_rng(1)
        ramp = np.tile(np.linspace(-0.05, 2, 640, dtype="f4"), (320, 1))
        planes = [ramp * g + rng.normal(0, 0.02, ramp.shape).astype("f4") for g in (1, 2)]
        light = np.where(ramp > 0.12, ramp, 0).astype("f4")  # patchy fit: black under 0.12
        light[100:112, 20:32] = 3
        out, _ = full.faint(light, planes, 1.0)
        rows = out[200:].mean(0)[40:600]
        smooth = np.convolve(rows, np.ones(20) / 20, "valid")
        self.assertTrue((np.diff(smooth[::20]) > 0).all())
        self.assertGreater(out[102:110, 22:30].mean(), 2.5)

    def test_stack_prefers_the_quiet_band_and_keeps_the_sum(self):
        rng = np.random.default_rng(2)
        noise = [rng.normal(0, s, (256, 256)).astype("f4") for s in (0.05, 0.4)]
        out = full.stack([1 + n for n in noise])
        self.assertAlmostEqual(float(out.mean()), 2, delta=0.02)
        self.assertLess(out.std(), 0.6 * (noise[0] + noise[1]).std())

    def test_wisps_lift_only_faint_dust_and_keep_the_order(self):
        x = np.tile(np.linspace(0, 1, 800, dtype="f4"), (64, 1))
        out = full.wisps(x, 1.0, 3.0)[32, 40:760]
        x = x[32, 40:760]
        self.assertGreater(out[0] / x[0], 1.9)
        self.assertTrue((np.diff(out) > -1e-6).all())
        np.testing.assert_allclose(out[x > 0.5], x[x > 0.5], rtol=0.01)

    def test_halo_slows_the_fade_without_moving_sky_grain_or_arms(self):
        x = np.tile(np.linspace(0, 1, 1200, dtype="f4"), (200, 1))
        grain = np.random.default_rng(3).normal(0, 0.02, x.shape).astype("f4")
        out = full.halo(x, 1.0, 1.5)[100, 80:1120]
        row = x[100, 80:1120]
        self.assertTrue((np.diff(out) > 0).all())
        self.assertGreater(out[row > 0.1][0], 0.14)
        np.testing.assert_allclose(out[row > 0.6], row[row > 0.6], atol=0.01)
        self.assertLess(abs(full.halo(grain, 1.0, 1.5) - grain).max(), 0.01)

    def test_calm_removes_patches_and_keeps_a_red_galaxy(self):
        rng = np.random.default_rng(4)
        patch = cv2.resize(rng.normal(0, 0.5, (10, 10)).astype("f4"), (640, 640))
        d = np.dstack([patch, 0 * patch, -patch])
        light = np.full((640, 640), 0.05, "f4")
        light[300:320, 300:320] = 1
        d[300:320, 300:320] = (1.5, -0.3, -0.8)
        out = full.calm(d.copy(), light, 1.0, share=0.9)
        far = np.s_[50:250, 50:250]
        self.assertLess(out[far].std(), 0.75 * d[far].std())
        np.testing.assert_allclose(out[305:315, 305:315], d[305:315, 305:315], atol=0.05)

    def test_soften_lowers_grain_and_keeps_stars(self):
        rng = np.random.default_rng(5)
        a = rng.normal(0, 0.02, (400, 400)).astype("f4")
        y, x = np.mgrid[:400, :400]
        star = np.exp(-((x - 200) ** 2 + (y - 200) ** 2) / (2 * 1.7**2)).astype("f4")
        out = full.soften(a + star, 0.45)
        self.assertLess(out[:150].std(), 0.75 * a[:150].std())
        self.assertGreater(out[200, 200], 0.97 * (a + star)[200, 200])
        self.assertAlmostEqual(float(out.mean()), float((a + star).mean()), delta=1e-3)

    def test_view_has_the_handedness_of_the_sky(self):
        # Array steps in (east, north) arcsec of the 5000 px frame: a column, then a row.
        column, row = np.array([-4.37, 2.42]), np.array([2.42, 4.37])
        yy, xx = np.mgrid[:4, :5]
        east = full.sky_view(xx * column[0] + yy * row[0])
        north = full.sky_view(xx * column[1] + yy * row[1])
        right = np.array([east[0, 1] - east[0, 0], north[0, 1] - north[0, 0]])
        down = np.array([east[1, 0] - east[0, 0], north[1, 0] - north[0, 0]])
        # Seen from the ground, east lies 90 degrees counterclockwise from north.
        self.assertGreater(right[0] * down[1] - right[1] * down[0], 0)


if __name__ == "__main__":
    unittest.main()
