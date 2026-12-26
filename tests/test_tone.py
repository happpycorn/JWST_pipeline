import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

from targets import l483
from targets.__main__ import Paths
from Toolkit import tone, unmix

BANDS = l483.BANDS
ANCHORS = l483.SPECTRUM.anchors[:3]


def basis():
    sample = np.random.default_rng(0).uniform(0.5, 1.5, (6, 4000))
    w = unmix.build_basis(l483.SPECTRUM, sample)[0]
    return (w / w.max(0)).astype("f"), np.full(6, 0.01, "f")


class ToneTests(unittest.TestCase):
    def setUp(self):
        self.fit = basis()
        self.true = np.random.default_rng(1).uniform(0.3, 5, (5, 300)).astype("f")
        self.seen = self.fit[0] @ self.true

    def solve(self):
        return unmix.descend(self.seen, *self.fit, ANCHORS, (3, 4, 0, 2, 1))

    def test_solver_recovers_mix_with_missing_f200w(self):
        self.seen[2, ::3] = np.nan
        got = self.solve()
        np.testing.assert_allclose(got, self.true, rtol=0.02, atol=0.02)

    def test_solver_accepts_signed_samples(self):
        self.seen[:, :50] = np.random.default_rng(2).normal(0, 0.01, (6, 50))
        got = self.solve()
        self.assertTrue(np.isfinite(got).all() and (got >= 0).all())
        self.assertLess(got[:3, :50].max(), 0.05)

    def test_f187n_excess_is_never_coloured_but_f470n_is_warm(self):
        base = l483.mix(self.true, self.fit[0])
        pa, h2 = self.true.copy(), self.true.copy()
        pa[3] += 5
        h2[4] += 1
        np.testing.assert_array_equal(base, l483.mix(pa, self.fit[0]))
        change = (l483.mix(h2, self.fit[0]) - base).mean(1)
        self.assertGreater(change[0], 5 * abs(change[1]))
        self.assertAlmostEqual(float(change[2]), 0, places=5)

    def test_combine_keeps_luminance(self):
        rng = np.random.default_rng(3)
        y = rng.uniform(0.001, 0.999, (64, 64)).astype("f")
        r = rng.normal(0, 0.8, (3, 64, 64)).astype("f")
        r -= tone.lum(r)
        x = tone.combine(y, r)
        self.assertLess(abs(tone.lum(x) - y).max(), 5e-7)
        self.assertTrue(0 <= x.min() and x.max() <= 1)

    def test_ghs_is_monotonic_over_the_core_range(self):
        start = tone.SETTINGS["ghs"]["black"] + 1e-3  # display() lifts anything darker
        y = np.r_[np.linspace(start, 1, 400), np.geomspace(1.01, 240, 400)]
        z = tone.shoulder(tone.ghs(y, **tone.SETTINGS["ghs"]), 0.90)
        self.assertTrue((np.diff(z) > 0).all() and 0 < z[0] and z[-1] < 1)

    def test_fill_keeps_observed_pixels_and_closes_holes(self):
        y, x = np.mgrid[:200, :240].astype("f")
        z = 1 + x / 240 + y / 200
        good = np.ones(z.shape, bool)
        good[80:110, 90:125] = False
        good[:, :9] = False
        out = tone.fill(np.where(good, z, np.nan), good)
        np.testing.assert_allclose(out[good], z[good], rtol=1e-6)
        self.assertLess(abs(out - z)[80:110, 90:125].max(), 0.08)

    def test_sharp_band_adds_shared_detail_only(self):
        rng = np.random.default_rng(2)
        y, x = np.mgrid[:240, :320]
        # Cloud with thin filaments, plus weak grain in the sharp band.
        truth = 1 + 0.3 * np.sin(x / 9.0) * np.sin(y / 11.0) + 0.8 * (abs((x + y) % 40 - 20) < 1.5)
        truth = truth.astype("f")
        soft = tone.cv.GaussianBlur(truth, (0, 0), 1.4)
        k = tone.SETTINGS["sharp"] | {"amount": 1.0}
        add = tone.sharpen(soft, truth + 0.01 * rng.standard_normal(truth.shape).astype("f"), k)
        inner = np.s_[30:-30, 30:-30]
        self.assertLess(
            abs(soft + add - truth)[inner].mean(), 0.9 * abs(soft - truth)[inner].mean()
        )
        noise = 1 + 0.1 * rng.standard_normal(truth.shape).astype("f")
        self.assertLess(tone.sharpen(soft, noise, k)[inner].std(), 0.05 * soft[inner].std())

    def test_fine_colour_follows_cloud_only(self):
        y = np.full((160, 240), 0.05, "f")
        y[:, 120:] = 1.0
        x = np.mgrid[:160, :240][1]
        red = np.where(x % 20 < 10, 1.5, 0.7).astype("f")
        rgb = np.stack([y * red, y, y])
        broad = np.zeros_like(rgb)
        s = tone.merge(tone.SETTINGS, {})
        out = tone.fine_chroma(rgb, broad, y, s)
        self.assertLess(abs(out[:, :, :80]).max(), 1e-6)
        self.assertGreater(out[0, 80, 160:].max() - out[0, 80, 160:].min(), 0.1)
        self.assertLess(abs(tone.lum(out)).max(), 1e-6)

    def test_highlight_lowers_the_glow_and_keeps_the_point(self):
        k = tone.SETTINGS["highlight"]
        y = np.linspace(0, 1, 2001).astype("f")
        z = tone.highlight(y, k)
        self.assertTrue((np.diff(z) > 0).all() and z[-1] < 1)
        np.testing.assert_array_equal(z[y <= k["start"]], y[y <= k["start"]])
        self.assertLess(np.interp(0.80, y, z), 0.76)
        self.assertAlmostEqual(float(np.interp(k["top"], y, z)), k["to"], places=3)
        steps = np.diff(z) / np.diff(y)
        self.assertLess(abs(np.diff(steps)).max(), 0.05)  # no kink that could band

    def test_ceiling_limits_colour_and_not_luminance(self):
        y = np.linspace(0.05, 0.9, 200).reshape(10, 20).astype("f")
        r = np.stack([y * 0 + 1.2, y * 0 - 0.6, y * 0 - 1.2]).astype("f")
        r -= tone.lum(r)
        rgb = tone.combine(y, r, 0.97)
        self.assertLessEqual(rgb.max(), 0.97 + 1e-6)
        self.assertLess(abs(tone.lum(rgb) - y).max(), 1e-6)

    def test_settings_override(self):
        s = tone.merge(tone.SETTINGS, {"ghs": {"white": 500}})
        self.assertEqual((s["ghs"]["white"], s["ghs"]["b"]), (500, -0.835))
        self.assertNotEqual(tone.SETTINGS["ghs"]["white"], 500)
        with self.assertRaises(KeyError):
            tone.merge(tone.SETTINGS, {"ghs": {"whit": 1}})

    def test_full_run_on_a_small_field(self):
        H, W = 620, 700
        rng = np.random.default_rng(4)
        y, x = np.mgrid[:H, :W]
        glow = np.exp(-((x - 500) ** 2 + (y - 150) ** 2) / 5000.0)  # right, low rows
        sky = dict(zip(BANDS, (0.55, 0.7, 0.62, 0.29, 0.48, 0.63)))
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "restored").mkdir()
            for i, band in enumerate(BANDS):
                a = (sky[band] + (i + 1) * glow + rng.normal(0, 0.01, (H, W))).astype("f")
                a[:, :20] = np.nan
                if band == "F444W":
                    a[145:155, 495:505] = np.nan
                planes = [fits.PrimaryHDU(), fits.ImageHDU(a, name="DISPLAY")]
                planes.append(fits.ImageHDU(np.isfinite(a).astype("u1"), name="FOOTPRINT"))
                fits.HDUList(planes).writeto(folder / "restored" / f"{band}.fits")
            l483.nebula(Paths(folder, folder))
            with fits.open(folder / "nebula/stretched.fits") as h:
                rgb, good = h[0].data.astype("f4"), h["FOOTPRINT"].data > 0
            saved = json.loads((folder / "nebula/settings.json").read_text())
        self.assertEqual(rgb.shape, (3, H, W))
        self.assertTrue(good[150, 500] and not good[:, :20].any() and not rgb[:, :, :20].any())
        level = tone.lum(rgb)
        self.assertGreater(level[150, 500], 0.8 * level[good].max())  # no black hole in the core
        self.assertEqual(saved["settings"]["ghs"], tone.SETTINGS["ghs"])
        self.assertLess(saved["luminance_error"], 1e-5)


if __name__ == "__main__":
    unittest.main()
