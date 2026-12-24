import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts import ic2163_edges as edges


def scene(shape=(320, 400), seed=1):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[: shape[0], : shape[1]]
    v = 0.4 + 0.3 * np.sin(x / 60) * np.cos(y / 45)
    for _ in range(25):
        a, b, f = rng.uniform(20, shape[1] - 20), rng.uniform(20, shape[0] - 20), rng.uniform(0.3, 2)
        v += f * np.exp(-((x - a) ** 2 + (y - b) ** 2) / 6)
    return v.astype("f4"), rng


class EdgesTest(unittest.TestCase):
    def test_repair_changes_only_marked_pixels(self):
        image, _ = scene()
        fix, alpha, code = image + 1, np.zeros_like(image), np.zeros(image.shape, "u1")
        alpha[10:14, 20:30], code[10:14, 20:30] = 1, 2
        less = np.zeros_like(image)
        less[50, 60:70] = 0.25
        dirty = image.copy()
        dirty[11, 22] = np.nan
        with tempfile.TemporaryDirectory() as folder:
            edges.save(Path(folder), "F555W", fix, alpha, code, {}, less)
            out = edges.repair(dirty, "F555W", folder)
        used = (alpha > 0) | (less > 0)
        np.testing.assert_array_equal(out[~used], image[~used])
        np.testing.assert_allclose(out[alpha > 0], fix[alpha > 0])
        np.testing.assert_allclose(out[less > 0], image[less > 0] - 0.25)
        self.assertTrue(np.isnan(dirty[11, 22]))

    def test_cover_joins_without_a_step_and_removes_a_bright_rim(self):
        v, rng = scene()
        i = 0.7 * v + 0.1
        true = 0.8 * v + 0.2 * i + 0.05
        blue = true + rng.normal(0, 0.02, v.shape).astype("f4")
        y, x = np.indices(v.shape)
        inside = y < 250 - 0.2 * x
        depth = edges.distance(inside)
        blue += np.where(depth < 6, 0.5, 0)
        out, share, _ = edges.cover(np.where(inside, blue, np.nan).astype("f4"), v, i)
        self.assertTrue(np.isfinite(out).all())
        deep = inside & (depth > 30)
        np.testing.assert_allclose(out[deep], blue[deep], rtol=1e-5)
        rim = inside & (depth < 6)
        self.assertLess(abs(np.median((out - true)[rim])), 0.03)
        self.assertLess(abs(np.median((out - true)[~inside])), 0.03)
        self.assertTrue((share[~inside] == 1).all())

    def test_neighbors_prefers_well_measured_pixels(self):
        a, w = np.ones((41, 41), "f4"), np.ones((41, 41), "f4")
        a[20, 20], w[20, 20] = 90, 0
        self.assertAlmostEqual(float(edges.neighbors(a, w)[20, 20]), 1, places=4)

    def test_enclosed_ignores_the_frame_edge(self):
        gap = np.zeros((40, 40), bool)
        gap[:5, :5] = gap[20:23, 20:23] = True
        found = edges.enclosed(gap)
        self.assertFalse(found[:5, :5].any())
        self.assertTrue(found[20:23, 20:23].all())

    def test_spike_model_follows_the_line(self):
        rng = np.random.default_rng(3)
        n = rng.normal(0, 0.05, (120, 300)).astype("f4")
        y, x = np.indices(n.shape)
        dist = (y - (90 - 0.2 * x)) / np.hypot(1, 0.2)
        line = 0.5 * np.exp(-(dist**2) / 4)
        w = np.ones_like(n)
        model = edges.spike(n + line, n, w, w, (0, 90), (299, 90 - 0.2 * 299))
        self.assertLess(np.abs(model - line)[:, 80:280].max(), 0.08)
        self.assertEqual(float(model[np.abs(dist) > 10].max()), 0)

    def test_infrared_takes_hot_pixels_but_keeps_sources(self):
        base, rng = scene((200, 260), 5)
        a = base + rng.normal(0, 0.02, base.shape).astype("f4")
        official = base - 4
        a[100:102, 130:132] += 3
        fix, code, _ = edges.infrared(a, official.astype("f4"))
        self.assertTrue((code[100:102, 130:132] == 5).all())
        self.assertLess(np.abs(fix - base)[100:102, 130:132].max(), 0.2)
        np.testing.assert_array_equal(fix[code == 0], a[code == 0])
        self.assertLess((code > 0).mean(), 0.01)

    def test_quiet_protects_a_star_seen_in_the_second_band(self):
        rng = np.random.default_rng(2)
        y, x = np.indices((160, 160))
        other = rng.normal(0.2, 0.05, x.shape)
        other += np.exp(-((x - 60) ** 2 + (y - 70) ** 2) / 6)
        calm = edges.quiet(other.astype("f4"))
        self.assertFalse(calm[68:73, 58:63].any())
        self.assertGreater(calm.mean(), 0.9)

    def test_cores_keep_a_star_round(self):
        y, x = np.indices((60, 60))
        star = 100 * np.exp(-((x - 30) ** 2 + (y - 30) ** 2) / 12)
        hole = np.hypot(x - 30, y - 30) < 2
        a = np.where(hole, 0, star).astype("f4")
        done = edges.cores(a, hole)
        self.assertTrue(done[hole].all())
        np.testing.assert_allclose(a[hole], star[hole], rtol=0.05)


if __name__ == "__main__":
    unittest.main()
