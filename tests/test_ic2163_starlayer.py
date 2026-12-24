import unittest

import numpy as np
from astropy.table import Table

from scripts.ic2163_starlayer import (
    GHOST,
    REPAIR,
    choose,
    membrane,
    screen,
    split,
    star_display,
    tint,
    unscreen,
)

SHAPE = (420, 520)


def star(dx, dy, light):
    """A round core with a wide wing, near the measured wallpaper profile."""
    r2 = dx**2 + dy**2
    return light * (300 * np.exp(-r2 / 5) + 60 / (1 + r2 / 9) ** 1.5)


def scene():
    """Sloped sky with grain, eight plain stars, one clipped star with a trail."""
    rng = np.random.default_rng(3)
    y, x = np.mgrid[: SHAPE[0], : SHAPE[1]].astype("f4")
    sky = 2 + 0.004 * x + 0.002 * y + rng.normal(0, 0.03, SHAPE)
    knot = 40 * np.exp(-((x - 330) ** 2 + (y - 300) ** 2) / 30)
    stars, light = [], np.zeros(SHAPE)
    spots = [(60, 60), (160, 50), (260, 60), (360, 50), (460, 70), (60, 350), (180, 370), (450, 360)]
    for i, (u, v) in enumerate(spots):
        stars.append({"id": str(i), "g": 18.0, "x": u, "y": v, "vx": 0.0, "vy": 0.0, "trail": []})
        light += star(x - u, y - v, 1.0)
    trail = [{"angle": 60.2, "ends": [40.0, 40.0]}]
    stars.insert(0, {"id": "b", "g": 15.0, "x": 230, "y": 210, "vx": 0.0, "vy": 0.0, "trail": trail})
    big = star(x - 230, y - 210, 12.0)
    c, s = np.cos(np.radians(60.2)), np.sin(np.radians(60.2))
    along, across = (x - 230) * c + (y - 210) * s, (y - 210) * c - (x - 230) * s
    seen = np.minimum(big, 600)
    seen[(np.abs(along) < 40) & (np.abs(across) < 3)] = 600
    return (sky + knot + light + seen).astype("f4"), sky + knot, light + big, stars


class StarLayerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image, cls.sky, cls.light, cls.stars = scene()
        cls.out = split(cls.image, cls.stars, "hst")

    def test_layers_add_up_to_the_input(self):
        starless, layer, mask, _ = self.out
        same = mask & (REPAIR | GHOST) == 0
        np.testing.assert_allclose((starless + layer)[same], self.image[same], atol=1e-3)

    def test_trail_goes_and_core_returns(self):
        starless, layer, _, notes = self.out
        self.assertTrue(notes["stars"][0]["clipped"])
        whole = starless + layer
        truth = self.sky + self.light
        # Halfway along the trail, and in the clipped core.
        self.assertLess(abs(whole[210 + 22, 230 + 12] - truth[210 + 22, 230 + 12]), 3)
        self.assertGreater(whole[210, 230], 0.6 * truth[210, 230])
        self.assertGreater(self.image[210 + 22, 230 + 12], 500)

    def test_starless_matches_the_sky_under_stars(self):
        starless = self.out[0]
        y, x = np.ogrid[: SHAPE[0], : SHAPE[1]]
        for s in self.stars:
            near = (x - s["x"]) ** 2 + (y - s["y"]) ** 2 < 12**2
            miss = starless[near] - self.sky[near]
            self.assertLess(abs(np.median(miss)), 0.12)
            self.assertGreater(np.std(starless[near]), 0.01)

    def test_knot_without_motion_stays(self):
        self.assertGreater(self.out[0][300, 330], 0.95 * self.sky[300, 330])

    def test_gaps_stay_gaps(self):
        a = self.image.copy()
        a[:, 400:430] = np.nan
        starless, layer, _, _ = split(a, self.stars, "hst")
        np.testing.assert_array_equal(np.isnan(starless), np.isnan(a))
        np.testing.assert_array_equal(np.isnan(layer), np.isnan(a))

    def test_only_moving_sources_are_stars(self):
        t = Table(
            {
                "phot_g_mean_mag": [15.0, 18.0, 18.0, 20.9],
                "parallax_over_error": [40.0, 0.5, 0.3, 0.2],
                "pmra": [3.0, 2.0, 0.1, 9.0],
                "pmdec": [0.0, 1.0, 0.1, 0.0],
            }
        )
        self.assertEqual(choose(t).tolist(), [True, True, False, False])

    def test_membrane_keeps_a_slope(self):
        y, x = np.mgrid[:40, :50].astype(float)
        a = 3 + 0.2 * x - 0.1 * y
        hole = (x - 25) ** 2 + (y - 20) ** 2 < 100
        z = np.where(hole, 0, a)
        np.testing.assert_allclose(membrane(z, hole), a, atol=1e-6)

    def test_screen_round_trip_and_neutral_luminance(self):
        rng = np.random.default_rng(1)
        base = rng.uniform(0, 0.6, (20, 20)).astype("f4")
        full = base + rng.uniform(0, 1, (20, 20)).astype("f4") * (1 - base)
        np.testing.assert_allclose(screen(base, unscreen(full, base)), full, atol=1e-5)
        note = {"id": "0", "x": 10.0, "y": 10.0, "outer": 9.0, "light10": 1.0}
        rgb = tint((20, 20), {"stars": [note]}, {"stars": [note]})
        out = star_display(full, base, rgb)
        self.assertLessEqual(out.max(), 1)
        np.testing.assert_allclose(
            out @ np.array([0.2126, 0.7152, 0.0722]), unscreen(full, base), atol=1e-3
        )


if __name__ == "__main__":
    unittest.main()
