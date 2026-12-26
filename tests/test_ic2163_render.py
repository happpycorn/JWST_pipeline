"""Star layers, component layers and display steps of the IC 2163 picture."""

import unittest

import cv2
import numpy as np
from astropy.table import Table
from scipy.optimize import nnls as reference

from targets import ic2163
from Toolkit import color, components, starlayer
from Toolkit import luminance as lum

ANCHORS = np.array([[0.16, 0.25, 0.28, 0.31], [0.03, 0.10, 0.23, 0.64]])
SKY, REF = 0.005, 2.8


class Components(unittest.TestCase):
    scale = ic2163.LAYERS.scale

    def test_known_mixture_is_recovered_with_and_without_blue(self):
        c = np.array([[[1.0, 0.0, 2.0]], [[0.5, 3.0, 0.2]]])
        x = np.tensordot(ANCHORS.T, c, 1)
        x[:2, 0, 2] = np.nan
        np.testing.assert_allclose(components.optical(x, ANCHORS, self.scale), c, atol=1e-5)

    def test_components_stay_nonnegative(self):
        x = np.array([0.0, 0.02, 0.2, 1.0]).reshape(4, 1, 1)
        self.assertGreaterEqual(components.optical(x, ANCHORS, self.scale).min(), 0)

    def test_third_anchor_separates_reddened_light(self):
        a = np.vstack([ANCHORS[0], [0.06, 0.19, 0.29, 0.46], ANCHORS[1]])
        c = np.eye(3)[:, None, :] * 5
        x = np.tensordot(a.T, c, 1)
        out = components.optical3(x, a, self.scale)
        np.testing.assert_array_equal(out[:, 0].argmax(0), [0, 1, 2])
        np.testing.assert_allclose(np.tensordot(a.T, out, 1), x, rtol=0.1)

    def test_typical_dust_leaves_no_excess_and_sign_survives(self):
        d = np.linspace(1, 9, 50)[None]
        old = np.full_like(d, 2.0)
        share = tuple(ic2163.LAYERS.infrared.values())
        x = np.stack([k * d + s * old for k, s in zip((1.0, 1.5, 0.6), share)])
        x[2, 0, 3] -= 0.4
        x[2, 0, 7] += 0.4
        train = np.ones((1, 50), bool)
        main, extra, _, _ = components.dust(x, share, old, train, np.array([1.5, 0.6]))
        np.testing.assert_allclose(main, d, atol=1e-6)
        self.assertAlmostEqual(extra[0, 3], -0.4)
        self.assertAlmostEqual(extra[0, 7], 0.4)
        self.assertAlmostEqual(extra[0, 20], 0)

    def test_open_gaps_are_not_invented(self):
        a = np.ones((200, 200), "f4")
        a[:80] = np.nan
        a[150:153, 100:103] = np.nan
        z = components.matched(a, 4)
        self.assertTrue(np.isnan(z[:30]).all())
        self.assertTrue(np.isfinite(z[60:]).all())

    def test_signed_active_sets(self):
        rng = np.random.default_rng(13029)
        b = rng.random((5, 7))
        data = rng.normal(size=(65, 7))
        data[0] = -1
        result = components.nnls(data, b)
        np.testing.assert_allclose(result, [reference(b.T, x)[0] for x in data], atol=1e-9)
        self.assertFalse(result[0].any())

    def test_fit_recovers_layers_and_names_residuals(self):
        rng = np.random.default_rng(4)
        a = np.array([[0.40, 0.30, 0.20, 0.10], [0.10, 0.20, 0.30, 0.40], [0.02, 0.08, 0.20, 0.70]])
        kind = rng.integers(0, 3, (400, 600))
        light = np.where(np.arange(3)[:, None, None] == kind, rng.uniform(1, 9, kind.shape), 0)
        optic = np.tensordot(a.T, light, 1)
        share = tuple(ic2163.LAYERS.infrared.values())
        optic *= 1 + 1e-4 * rng.normal(size=optic.shape)
        warm = [k * light[0] + s * optic[3] for k, s in zip((1.0, 1.5, 0.6), share)]
        info = {}
        out = components.fit(ic2163.LAYERS, np.stack([*optic, *warm]).astype("f4"), info)
        np.testing.assert_allclose(info["anchors"], a, atol=1e-3)
        np.testing.assert_allclose(info["dust_color"], [1.5, 0.6], atol=1e-2)
        np.testing.assert_allclose(out["DUST"], light[0], atol=0.1)
        self.assertEqual(list(out), [*components.LAYERS, "PAHBAL", "RES555", "RES336"])


class Color(unittest.TestCase):
    def scene(self):
        w = np.full((4, 128, 160), 0.5, "f4")
        return w, np.full((256, 320), 1.5, "f4"), np.full((256, 320), 0.5, "f4")

    def test_paint_keeps_luminance_and_range(self):
        rng = np.random.default_rng(1)
        w = rng.gamma(1.0, 0.7, (4, 60, 80)).astype("f4")
        sky, ref = components.levels(w, ic2163.SHARE)
        star, dust = (color.up(z, (120, 160)) for z in (w[:3].sum(0), w[3]))
        y = star + dust
        f = np.clip(0.3 * y / ref, 0, 0.95)
        for colors in ic2163.MOODS.values():
            out = color.paint(f, color.fine_hue(w, star, dust, colors), y, sky, ref)
            self.assertTrue(np.isfinite(out).all())
            np.testing.assert_allclose(out @ color.LUMA, f, atol=2e-3)

    def test_even_scene_mixes_in_proportion(self):
        w, star, dust = self.scene()
        colors = color.linear(ic2163.MOODS["gold"])
        mix = (colors / (colors @ color.LUMA)[:, None]).mean(0)
        fine = color.fine_hue(w, star, dust, ic2163.MOODS["gold"])
        np.testing.assert_allclose(fine[128, 160], mix - 1, atol=2e-3)
        np.testing.assert_allclose(fine @ color.LUMA, 0, atol=2e-3)

    def test_filaments_and_lanes_turn_warm(self):
        w, star, dust = self.scene()
        dust[100:104] *= 3
        star[180:186] *= 0.4
        d = color.fine_hue(w, star, dust, ic2163.MOODS["gold"])
        warm = d[..., 0] - d[..., 2]
        self.assertGreater(warm[102, 160], warm[30, 160] + 0.1)
        self.assertGreater(warm[183, 160], warm[30, 160] + 0.1)
        self.assertTrue(np.isfinite(d).all())

    def test_calm_removes_patches_and_keeps_a_red_galaxy(self):
        rng = np.random.default_rng(4)
        patch = cv2.resize(rng.normal(0, 0.5, (10, 10)).astype("f4"), (640, 640))
        d = np.dstack([patch, 0 * patch, -patch])
        light = np.full((640, 640), 0.05, "f4")
        light[300:320, 300:320] = 1
        d[300:320, 300:320] = (1.5, -0.3, -0.8)
        out = color.calm(d.copy(), light, 1.0, share=0.9)
        far = np.s_[50:250, 50:250]
        self.assertLess(out[far].std(), 0.75 * d[far].std())
        np.testing.assert_allclose(out[305:315, 305:315], d[305:315, 305:315], atol=0.05)


class Light(unittest.TestCase):
    def test_flat_light_has_no_detail_and_gaps_are_neutral(self):
        a = np.full((80, 80), 3.0, "f4")
        a[20:60, 20:60] = np.nan
        np.testing.assert_allclose(lum.detail(a, 0.21, 0.1, 0.6, 0.05), 1, atol=1e-4)

    def test_detail_restores_a_point_source(self):
        a = np.ones((81, 81), "f4")
        a[40, 40] = 5
        r = lum.detail(a, 0.21, 0.01, 0.6, 0.05)
        self.assertGreater(r[40, 40], 3)
        self.assertLess(r[40, 44], 1)

    def test_returned_grain_does_not_outline_a_thin_exposure(self):
        rng = np.random.default_rng(7)
        grain = rng.normal(0, 0.02, (400, 400)).astype("f4")
        grain[:, 300:] *= 4
        out = lum.grained(np.ones_like(grain), grain, 0.5) - 1
        self.assertAlmostEqual(float(out[:, :250].std()), 0.01, delta=0.001)
        self.assertLess(out[:, 350:].std(), 1.3 * out[:, :250].std())

    def test_dimmer_keeps_hue(self):
        a = np.full((4, 4, 3), (40000, 30000, 20000), "uint16")
        x, y = (color.linear(z[0, 0] / 65535) for z in (a, lum.dimmer(a)))
        self.assertLess(y.sum(), 0.9 * x.sum())
        np.testing.assert_allclose(y / y.sum(), x / x.sum(), atol=1e-3)

    def test_only_bright_knots_are_tamed(self):
        z = np.full((200, 200), 1.0, "f4")
        z[80:120, 80:120] = 40
        out = lum.tame(z)
        self.assertGreater(out[5, 5], 0.97)
        self.assertLess(out[100, 100], 0.4 * 40)

    def test_faint_light_fades_smoothly_and_keeps_compact_sources(self):
        rng = np.random.default_rng(1)
        ramp = np.tile(np.linspace(-0.05, 2, 640, dtype="f4"), (320, 1))
        planes = [ramp * g + rng.normal(0, 0.02, ramp.shape).astype("f4") for g in (1, 2)]
        light = np.where(ramp > 0.12, ramp, 0).astype("f4")  # patchy fit: black under 0.12
        light[100:112, 20:32] = 3
        out, _ = lum.faint(light, planes, 1.0)
        rows = out[200:].mean(0)[40:600]
        smooth = np.convolve(rows, np.ones(20) / 20, "valid")
        self.assertTrue((np.diff(smooth[::20]) > 0).all())
        self.assertGreater(out[102:110, 22:30].mean(), 2.5)

    def test_stack_prefers_the_quiet_band_and_keeps_the_sum(self):
        rng = np.random.default_rng(2)
        noise = [rng.normal(0, s, (256, 256)).astype("f4") for s in (0.05, 0.4)]
        out = lum.stack([1 + n for n in noise])
        self.assertAlmostEqual(float(out.mean()), 2, delta=0.02)
        self.assertLess(out.std(), 0.6 * (noise[0] + noise[1]).std())

    def test_wisps_lift_only_faint_dust_and_keep_the_order(self):
        x = np.tile(np.linspace(0, 1, 800, dtype="f4"), (64, 1))
        out = lum.wisps(x, 1.0, 3.0)[32, 40:760]
        x = x[32, 40:760]
        self.assertGreater(out[0] / x[0], 1.9)
        self.assertTrue((np.diff(out) > -1e-6).all())
        np.testing.assert_allclose(out[x > 0.5], x[x > 0.5], rtol=0.01)

    def test_halo_slows_the_fade_without_moving_sky_grain_or_arms(self):
        x = np.tile(np.linspace(0, 1, 1200, dtype="f4"), (200, 1))
        grain = np.random.default_rng(3).normal(0, 0.02, x.shape).astype("f4")
        out = lum.halo(x, 1.0, 1.5)[100, 80:1120]
        row = x[100, 80:1120]
        self.assertTrue((np.diff(out) > 0).all())
        self.assertGreater(out[row > 0.1][0], 0.14)
        np.testing.assert_allclose(out[row > 0.6], row[row > 0.6], atol=0.01)
        self.assertLess(abs(lum.halo(grain, 1.0, 1.5) - grain).max(), 0.01)

    def test_soften_lowers_grain_and_keeps_stars(self):
        rng = np.random.default_rng(5)
        a = rng.normal(0, 0.02, (400, 400)).astype("f4")
        y, x = np.mgrid[:400, :400]
        star = np.exp(-((x - 200) ** 2 + (y - 200) ** 2) / (2 * 1.7**2)).astype("f4")
        out = lum.soften(a + star, 0.45)
        self.assertLess(out[:150].std(), 0.75 * a[:150].std())
        self.assertGreater(out[200, 200], 0.97 * (a + star)[200, 200])
        self.assertAlmostEqual(float(out.mean()), float((a + star).mean()), delta=1e-3)

    def test_view_has_the_handedness_of_the_sky(self):
        # Array steps in (east, north) arcsec of the 5000 px frame: a column, then a row.
        column, row = np.array([-4.37, 2.42]), np.array([2.42, 4.37])
        yy, xx = np.mgrid[:4, :5]
        east = ic2163.sky_view(xx * column[0] + yy * row[0])
        north = ic2163.sky_view(xx * column[1] + yy * row[1])
        right = np.array([east[0, 1] - east[0, 0], north[0, 1] - north[0, 0]])
        down = np.array([east[1, 0] - east[0, 0], north[1, 0] - north[0, 0]])
        # Seen from the ground, east lies 90 degrees counterclockwise from north.
        self.assertGreater(right[0] * down[1] - right[1] * down[0], 0)


def galaxy(n=320):
    y, x = np.mgrid[:n, :n].astype("f4")
    r = np.hypot(x - 160, y - 160)
    star = 2.0 * np.exp(-r / 60) + 300 / (1 + (r / 6) ** 2) ** 1.2
    dust = 0.4 * np.exp(-((r - 90) ** 2) / 200)
    return star.astype("f4"), dust.astype("f4"), r


class Chain(unittest.TestCase):
    def setUp(self):
        self.small = {"split": {"nuclei": [[160, 160, 60]]}, "lhe": {"radius": 100.0}}

    def test_stretch_rises_and_starts_at_zero(self):
        v = lum.ghs(np.linspace(0, 45, 5000), **lum.SETTINGS["ghs"])
        self.assertAlmostEqual(float(v[0]), 0, places=5)
        self.assertTrue((np.diff(v) > 0).all())
        self.assertLess(float(v[-1]), 1)

    def test_finish_rises(self):
        for toe in (0.0, 0.6):
            p = lum.settings(finish={"toe": toe})["finish"]
            v = lum.finish(np.linspace(0, 1.05, 4000, dtype="f4"), p)
            self.assertTrue((np.diff(v) >= -1e-6).all())
            self.assertGreaterEqual(float(v.min()), 0)

    def test_troughs_ignore_an_edge_but_find_a_lane(self):
        x = np.arange(400, dtype="f4")
        edge = np.tile(0.3 + 0.3 / (1 + np.exp(-(x - 200) / 6)), (400, 1)).astype("f4")
        lane = edge - 0.1 * np.exp(-((x - 300) ** 2) / 50)
        args = [12, 36], [0.5, 0.6]
        plain_edge = lum.troughs(edge, *args)[100:300]
        with_lane = lum.troughs(lane.astype("f4"), *args)[100:300]
        self.assertGreater(with_lane[:, 300].mean(), 0.02)
        self.assertLess(plain_edge.max(), 0.1 * with_lane[:, 300].mean())

    def test_flat_image_stays_flat(self):
        v = np.full((256, 256), 0.4, "f4")
        p = lum.SETTINGS
        for out in (
            lum.hdr(v, p["hdr"]),
            lum.lhe(v, {**p["lhe"], "radius": 60.0}),
            lum.fine(v, p["detail"]),
            lum.clouds(v, v, {**p["clouds"], "radii": [12, 36, 60, 90]}),
        ):
            self.assertLess(float(np.ptp(out)), 2e-3)
            self.assertAlmostEqual(float(out.mean()), 0.4, delta=3e-3)

    def test_nucleus_stays_brightest_and_falls_outward(self):
        star, dust, r = galaxy()
        v = lum.chain(star, dust, SKY, REF, lum.settings(**self.small))
        rings = [float(np.median(v[(r >= a) & (r < a + 4)])) for a in (0, 8, 16, 30, 50)]
        self.assertEqual(rings, sorted(rings, reverse=True))
        self.assertLess(rings[0], 0.995)

    def test_star_plane_never_darkens_and_is_local(self):
        star, dust, _ = galaxy()
        extra = np.zeros_like(star)
        extra[60:63, 60:63] = 200
        p = lum.settings(**self.small, clouds={"clear": 4.0})
        none = lum.chain(star, dust, SKY, REF, p, np.zeros_like(star))
        with_star = lum.chain(star, dust, SKY, REF, p, extra)
        self.assertGreater(float(with_star[61, 61]), 0.9)
        self.assertGreater(float((with_star - none).min()), -1e-3)
        self.assertLess(float(np.abs(with_star - none)[120:].max()), 1e-3)

    def test_split_keeps_total_light_and_nucleus(self):
        star, dust, _ = galaxy()
        y = star + dust
        y[60:63, 60:63] += 100
        mask, rest = lum.split(y, lum.settings(**self.small)["split"])
        self.assertLess(float(rest[61, 61]), 5)
        self.assertEqual(float(mask[160, 160]), 0)
        self.assertTrue((rest <= y).all())

    def test_unknown_parameter_is_refused(self):
        with self.assertRaises(KeyError):
            lum.settings(hdr={"amonut": 1})

    def test_input_is_not_changed_and_gaps_are_finite(self):
        star, dust, _ = galaxy()
        star[:20] = np.nan
        copy = star.copy()
        v = lum.chain(star, dust, SKY, REF, lum.settings(lhe={"radius": 100.0}))
        np.testing.assert_array_equal(star, copy)
        self.assertTrue(np.isfinite(v).all())
        self.assertTrue(v.min() >= 0 and v.max() <= 1)


SHAPE = (420, 520)


def profile(dx, dy, light):
    """A round core with a wide wing, near the measured star profile."""
    r2 = dx**2 + dy**2
    return light * (300 * np.exp(-r2 / 5) + 60 / (1 + r2 / 9) ** 1.5)


def field():
    """Sloped sky with grain, eight plain stars, one clipped star with a trail."""
    rng = np.random.default_rng(3)
    y, x = np.mgrid[: SHAPE[0], : SHAPE[1]].astype("f4")
    sky = 2 + 0.004 * x + 0.002 * y + rng.normal(0, 0.03, SHAPE)
    knot = 40 * np.exp(-((x - 330) ** 2 + (y - 300) ** 2) / 30)
    stars, light = [], np.zeros(SHAPE)
    spots = [
        (60, 60), (160, 50), (260, 60), (360, 50), (460, 70), (60, 350), (180, 370), (450, 360),
    ]  # fmt: skip
    for i, (u, v) in enumerate(spots):
        stars.append({"id": str(i), "g": 18.0, "x": u, "y": v, "vx": 0.0, "vy": 0.0, "trail": []})
        light += profile(x - u, y - v, 1.0)
    trail = [{"angle": 60.2, "ends": [40.0, 40.0]}]
    big = {"id": "b", "g": 15.0, "x": 230, "y": 210, "vx": 0.0, "vy": 0.0, "trail": trail}
    stars.insert(0, big)
    big = profile(x - 230, y - 210, 12.0)
    c, s = np.cos(np.radians(60.2)), np.sin(np.radians(60.2))
    along, across = (x - 230) * c + (y - 210) * s, (y - 210) * c - (x - 230) * s
    seen = np.minimum(big, 600)
    seen[(np.abs(along) < 40) & (np.abs(across) < 3)] = 600
    return (sky + knot + light + seen).astype("f4"), sky + knot, light + big, stars


class StarLayer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image, cls.sky, cls.light, cls.stars = field()
        cls.out = starlayer.split(cls.image, cls.stars, "hst", ghost=ic2163.STARS["ghost"])

    def test_layers_add_up_to_the_input(self):
        whole, layer, mask, _ = self.out
        same = mask & (starlayer.REPAIR | starlayer.GHOST) == 0
        np.testing.assert_allclose((whole + layer)[same], self.image[same], atol=1e-3)

    def test_trail_goes_and_core_returns(self):
        starless, layer, _, notes = self.out
        self.assertTrue(notes["stars"][0]["clipped"])
        whole, truth = starless + layer, self.sky + self.light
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
        starless, layer, _, _ = starlayer.split(a, self.stars, "hst")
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
        self.assertEqual(starlayer.choose(t).tolist(), [True, True, False, False])

    def test_membrane_keeps_a_slope(self):
        y, x = np.mgrid[:40, :50].astype(float)
        a = 3 + 0.2 * x - 0.1 * y
        hole = (x - 25) ** 2 + (y - 20) ** 2 < 100
        z = np.where(hole, 0, a)
        np.testing.assert_allclose(starlayer.membrane(z, hole), a, atol=1e-6)

    def test_screen_round_trip_and_neutral_luminance(self):
        rng = np.random.default_rng(1)
        base = rng.uniform(0, 0.6, (20, 20)).astype("f4")
        full = base + rng.uniform(0, 1, (20, 20)).astype("f4") * (1 - base)
        layer = starlayer.unscreen(full, base)
        np.testing.assert_allclose(starlayer.screen(base, layer), full, atol=1e-5)
        note = {"id": "0", "x": 10.0, "y": 10.0, "outer": 9.0, "light10": 1.0}
        rgb = starlayer.tint((20, 20), {"stars": [note]}, {"stars": [note]})
        out = starlayer.star_display(full, base, rgb)
        self.assertLessEqual(out.max(), 1)
        np.testing.assert_allclose(out @ color.LUMA, layer, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
