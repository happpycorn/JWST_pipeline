import unittest

import numpy as np

from scripts import ic2163_tone as tone

SKY, REF = 0.005, 2.8


def scene(n=320):
    y, x = np.mgrid[:n, :n].astype("f4")
    r = np.hypot(x - 160, y - 160)
    star = 2.0 * np.exp(-r / 60) + 300 / (1 + (r / 6) ** 2) ** 1.2
    dust = 0.4 * np.exp(-((r - 90) ** 2) / 200)
    return star.astype("f4"), dust.astype("f4"), r


def plain(**changes):
    return tone.settings("medium", **changes)


class Tone(unittest.TestCase):
    def test_stretch_rises_and_starts_at_zero(self):
        z = np.linspace(0, 45, 5000)
        v = tone.ghs(z, tone.BASE["ghs"])
        self.assertAlmostEqual(float(v[0]), 0, places=5)
        self.assertTrue((np.diff(v) > 0).all())
        self.assertLess(float(v[-1]), 1)

    def test_finish_rises_for_every_strength(self):
        for name in tone.STRENGTHS:
            v = tone.finish(np.linspace(0, 1.05, 4000, dtype="f4"), tone.settings(name)["finish"])
            self.assertTrue((np.diff(v) >= -1e-6).all(), name)
            self.assertGreaterEqual(float(v.min()), 0)

    def test_troughs_ignore_an_edge_but_find_a_lane(self):
        x = np.arange(400, dtype="f4")
        edge = np.tile(0.3 + 0.3 / (1 + np.exp(-(x - 200) / 6)), (400, 1)).astype("f4")
        lane = edge - 0.1 * np.exp(-((x - 300) ** 2) / 50)
        args = [12, 36], [0.5, 0.6]
        plain_edge = tone.troughs(edge, *args)[100:300]
        with_lane = tone.troughs(lane.astype("f4"), *args)[100:300]
        self.assertGreater(with_lane[:, 300].mean(), 0.02)
        self.assertLess(plain_edge.max(), 0.1 * with_lane[:, 300].mean())

    def test_flat_image_stays_flat(self):
        v = np.full((256, 256), 0.4, "f4")
        p = tone.BASE
        for out in (
            tone.hdr(v, p["hdr"]),
            tone.lhe(v, {**p["lhe"], "radius": 60.0}),
            tone.fine(v, p["detail"]),
            tone.clouds(v, v, {**p["clouds"], "radii": [12, 36, 60, 90]}),
        ):
            self.assertLess(float(np.ptp(out)), 2e-3)
            self.assertAlmostEqual(float(out.mean()), 0.4, delta=3e-3)

    def test_nucleus_stays_brightest_and_falls_outward(self):
        star, dust, r = scene()
        p = plain(split={"nuclei": [[160, 160, 60]]}, lhe={"radius": 100.0})
        v = tone.chain(star, dust, SKY, REF, p)
        rings = [float(np.median(v[(r >= a) & (r < a + 4)])) for a in (0, 8, 16, 30, 50)]
        self.assertEqual(rings, sorted(rings, reverse=True))
        self.assertLess(rings[0], 0.995)

    def test_star_plane_never_darkens_and_is_local(self):
        star, dust, _ = scene()
        extra = np.zeros_like(star)
        extra[60:63, 60:63] = 200
        p = plain(split={"nuclei": [[160, 160, 60]]}, lhe={"radius": 100.0}, clouds={"clear": 4.0})
        none = tone.chain(star, dust, SKY, REF, p, np.zeros_like(star))
        with_star = tone.chain(star, dust, SKY, REF, p, extra)
        self.assertGreater(float(with_star[61, 61]), 0.9)
        self.assertGreater(float((with_star - none).min()), -1e-3)
        self.assertLess(float(np.abs(with_star - none)[120:].max()), 1e-3)

    def test_split_keeps_total_light_and_nucleus(self):
        star, dust, _ = scene()
        y = star + dust
        y[60:63, 60:63] += 100
        mask, rest = tone.split(y, {**tone.BASE["split"], "nuclei": [[160, 160, 60]]})
        self.assertLess(float(rest[61, 61]), 5)
        self.assertEqual(float(mask[160, 160]), 0)
        self.assertTrue((rest <= y).all())

    def test_unknown_parameter_is_refused(self):
        with self.assertRaises(KeyError):
            tone.settings("medium", hdr={"amonut": 1})

    def test_input_is_not_changed_and_gaps_are_finite(self):
        star, dust, _ = scene(320)
        star[:20] = np.nan
        copy = star.copy()
        v = tone.chain(star, dust, SKY, REF, plain(lhe={"radius": 100.0}))
        np.testing.assert_array_equal(star, copy)
        self.assertTrue(np.isfinite(v).all())
        self.assertTrue(0 <= v.min() and v.max() <= 1)


if __name__ == "__main__":
    unittest.main()
