import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

from scripts import l483_tone as tone
from scripts.run_l483_rgb_narrow import BANDS, build_basis


def basis():
    sample = np.random.default_rng(0).uniform(0.5, 1.5, (6, 4000))
    w, _, _, _ = build_basis(sample)
    return (w / w.max(0)).astype("f"), np.full(6, 0.01, "f"), 0.08


class L483ToneTests(unittest.TestCase):
    def setUp(self):
        self.fit = basis()
        self.true = np.random.default_rng(1).uniform(0.3, 5, (5, 300)).astype("f")
        self.seen = self.fit[0] @ self.true

    def test_solver_recovers_mix_with_missing_f200w(self):
        self.seen[2, ::3] = np.nan
        got = tone.project(self.seen, self.fit)
        np.testing.assert_allclose(got, self.true, rtol=0.02, atol=0.02)

    def test_solver_accepts_signed_samples(self):
        self.seen[:, :50] = np.random.default_rng(2).normal(0, 0.01, (6, 50))
        got = tone.project(self.seen, self.fit)
        self.assertTrue(np.isfinite(got).all() and (got >= 0).all())
        self.assertLess(got[:3, :50].max(), 0.05)

    def test_f187n_excess_is_never_coloured_but_f470n_is_warm(self):
        base = tone.channels(self.true, self.fit, tone.SETTINGS)
        pa, h2 = self.true.copy(), self.true.copy()
        pa[3] += 5
        h2[4] += 1
        np.testing.assert_array_equal(base, tone.channels(pa, self.fit, tone.SETTINGS))
        change = (tone.channels(h2, self.fit, tone.SETTINGS) - base).mean(1)
        self.assertGreater(change[0], 5 * abs(change[1]))
        self.assertAlmostEqual(float(change[2]), 0, places=5)

    def test_n159_constants_reproduce_the_n159_mix(self):
        s = tone.merge(tone.SETTINGS, {
            "warm": {"zero": 4, "scale": 54}, "mid": {"zero": 2.1, "scale": 16},
            "red": {"zero": 6.5, "scale": 39}, "blue": {"zero": 4.6, "scale": 12}})
        b, m, r, _, p = h = self.true * 10
        w = self.fit[0][5]
        u = (w[1] * m + w[2] * r + p - 4) / 54 + 0.003
        g = 0.47 * ((m - 2.1) / 16 - 0.019) + 0.095 * u + 0.435 * ((r - 6.5) / 39 + 0.027)
        z = 0.73 * ((m - 2.1) / 16 - 0.019) + 0.37 * ((b - 4.6) / 12 - 0.008)
        np.testing.assert_allclose(tone.lum(tone.channels(h, self.fit, s)),
                                   0.39 * 1.09 * u + 0.43 * g + 0.18 * z, rtol=1e-5, atol=1e-6)

    def test_combine_keeps_luminance(self):
        rng = np.random.default_rng(3)
        y = rng.uniform(0.001, 0.999, (64, 64)).astype("f")
        r = rng.normal(0, 0.8, (3, 64, 64)).astype("f")
        r -= tone.lum(r)
        x = tone.combine(y, r)
        self.assertLess(abs(tone.lum(x) - y).max(), 5e-7)
        self.assertTrue(0 <= x.min() and x.max() <= 1)

    def test_ghs_is_monotonic_over_the_core_range(self):
        start = tone.SETTINGS["ghs"]["black"] + 1e-3      # display() lifts anything darker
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
        self.assertLess(abs(soft + add - truth)[inner].mean(), 0.9 * abs(soft - truth)[inner].mean())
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
        self.assertLess(abs(np.diff(steps)).max(), 0.05)      # no kink that could band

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
        glow = np.exp(-((x - 500) ** 2 + (y - 150) ** 2) / 5000.0)   # right, low rows
        sky = dict(zip(BANDS, (0.55, 0.7, 0.62, 0.29, 0.48, 0.63)))
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for i, band in enumerate(BANDS):
                a = (sky[band] + (i + 1) * glow + rng.normal(0, 0.01, (H, W))).astype("f")
                a[:, :20] = np.nan
                if band == "F444W":
                    a[145:155, 495:505] = np.nan
                fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(a, name="DISPLAY"),
                              fits.ImageHDU(np.isfinite(a).astype("u1"), name="FOOTPRINT")]
                             ).writeto(folder / f"{band}.fits")
            out = folder / "out"
            tone.run(folder, out, {"threads": 2, "lhe": {"radius": 60}})
            rgb = fits.getdata(out / "SL_stretched.fits")
            good = fits.getdata(out / "SL_stretched.fits", "FOOTPRINT") > 0
            view = tone.cv.imread(str(out / "preview.png")).sum(2)
            pre = fits.getdata(out / "Y_preDN.fits")
            saved = json.loads((out / "settings.json").read_text())
        self.assertEqual(rgb.shape, (3, H, W))
        self.assertTrue(good[150, 500] and not good[:, :20].any() and not rgb[:, :, :20].any())
        level = tone.lum(rgb)
        self.assertGreater(level[150, 500], 0.8 * level[good].max())   # no black hole in the core
        self.assertEqual(np.isfinite(pre).sum(), good.sum())
        row = np.unravel_index(view.argmax(), view.shape)[0]
        self.assertGreater(row, H // 2)                                # bottom-up FITS, north-up PNG
        self.assertEqual(saved["settings"]["lhe"]["radius"], 60)


if __name__ == "__main__":
    unittest.main()
