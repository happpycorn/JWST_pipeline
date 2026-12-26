"""Numerical checks of the shared functions that prepare the IC 2163 bands."""

import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

import config  # noqa: F401  Sets the thread counts first.
from telescopes.jwst import detector_sky as sky
from Toolkit import chipsky, deconvolve, denoise, groups, matched, repair

VISIT = np.repeat(np.arange(8), 6)


N = 241
PICK = {"steps": 3, "inner": 8, "outer": 12, "level": 6.0}


def airy_like():
    """Core plus a first ring and a weak wing, close to F770W."""
    r = deconvolve.radius()
    p = np.exp(-0.5 * (r / 2.35) ** 2) + 0.02 * np.exp(-0.5 * ((r - 7) / 2.0) ** 2)
    p += 3e-4 / (1 + (r / 10) ** 2)
    p *= deconvolve.taper(r, 50, 60)
    return (p / p.sum()).astype("f4")


def spread(a, psf):
    return cv2.filter2D(a.astype("f4"), -1, psf, borderType=cv2.BORDER_REFLECT_101)


def half_width(line):
    fine = np.interp(np.arange(0, len(line), 0.02), np.arange(len(line)), line)
    return (fine > fine.max() / 2).sum() * 0.02


class Deconvolve(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(5)
        cls.psf = airy_like()
        cls.sky = deconvolve.gauss(rng.normal(size=(N, N)).astype("f4"), 1.0)
        cls.sky *= 0.02 / cls.sky.std()
        cls.s = deconvolve.noise(np.pad(cls.sky, ((0, 80), (0, 80)), "reflect"))[0]
        cls.r = deconvolve.radius(N // 2)

    def run_on(self, a):
        return deconvolve.deconvolve(a.astype("f4"), self.psf, self.s, **PICK)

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

    def test_match_reaches_the_asked_width(self):
        psf = deconvolve.bell(0.38, 0.05).astype("f4")
        a = np.zeros((N, N), "f4")
        a[120, 120] = 100
        out = deconvolve.match(spread(a, psf), psf, 0.60)
        self.assertAlmostEqual(half_width(out[120]) * 0.05, 0.60, delta=0.02)
        self.assertAlmostEqual(float(out.sum()), 100, delta=2)


def star(width, wing=0.12):
    r = matched.radii(matched.R)
    p = np.exp(-4 * np.log(2) * (r / width) ** 2) / width**2
    q = np.exp(-4 * np.log(2) * (r / 11) ** 2) / 121
    return matched.round_psf((1 - wing) * p / p.sum() + wing * q / q.sum())


class Matched(unittest.TestCase):
    def test_kernels_bring_two_widths_to_one_target_without_deep_rings(self):
        out = []
        for width in (3.9, 4.1):
            psf = star(width)
            k = matched.design(psf)
            self.assertAlmostEqual(k.sum(), 0, places=10)
            z = matched.restored_psf(psf, k)
            self.assertLess(matched.fwhm(z, 0.05), 0.92 * matched.fwhm(psf, 0.05))
            self.assertGreater(z.min() / z.max(), -0.01)
            out.append(matched.fwhm(z, 0.05))
        self.assertLess(
            abs(out[0] - out[1]),
            0.6 * (matched.fwhm(star(4.1), 0.05) - matched.fwhm(star(3.9), 0.05)),
        )

    def test_restore_keeps_flux_constant_light_and_gaps(self):
        psf = star(4.0)
        a = np.full((160, 160), -0.5, "f4")
        a[60 - matched.R : 61 + matched.R, 60 - matched.R : 61 + matched.R] += (100 * psf).astype(
            "f4"
        )
        a[100:140, 100:140] = np.nan
        out = matched.restore(a, matched.design(psf), np.ones(a.shape, "f4"))
        np.testing.assert_array_equal(np.isfinite(a), np.isfinite(out))
        np.testing.assert_allclose(out[5:15, 100:150], -0.5, atol=1e-5)
        box = np.s_[
            60 - matched.R - matched.K : 61 + matched.R + matched.K,
            60 - matched.R - matched.K : 61 + matched.R + matched.K,
        ]
        np.testing.assert_allclose((out[box] + 0.5).sum(), 100, rtol=0.01)
        self.assertGreater(out[60, 60], 1.2 * a[60, 60])

    def test_strength_is_shared_and_zero_where_told(self):
        rng = np.random.default_rng(1)
        a = rng.normal(0, 0.1, (300, 300)).astype("f4")
        b = a.copy()
        b[:, :40] = np.nan
        w = np.full(a.shape, 100, "f4")
        mask = np.zeros(a.shape, "u1")
        mask[200:220, 200:220] = 1
        s = matched.common_strength([a, b], [w, np.where(np.isfinite(b), w, 0)], mask)
        self.assertEqual(s[:, :40].max(), 0)
        self.assertEqual(s[200:220, 200:220].max(), 0)
        self.assertGreater(s[100, 150], 0.999)
        # The mask edge must not make a step.
        self.assertLess(np.abs(np.diff(s, axis=1)).max(), 0.2)

    def test_narrow_and_very_bright_stars_get_less(self):
        rng = np.random.default_rng(3)
        a = 1 + denoise.gauss(rng.normal(0, 0.05, (400, 400)).astype("f4"), 1.2)
        r = lambda y, x: np.hypot(*(np.mgrid[:400, :400] - np.array([[[y]], [[x]]])))
        for y, x, w, p in ((80, 80, 4.0, 12), (80, 300, 3.2, 12), (300, 80, 4.0, 3000)):
            a += (p * np.exp(-4 * np.log(2) * (r(y, x) / w) ** 2)).astype("f4")
        weight = np.full(a.shape, 2500, "f4")
        s = matched.star_care(a, weight, np.ones(a.shape, bool), 0.2, 0.05)
        self.assertGreater(s[80, 80], 0.95)
        self.assertLess(s[80, 300], 0.1)
        self.assertLess(s[300, 80], 0.01)
        self.assertEqual(s[200, 200], 1)

    def test_only_clipped_stars_are_masked(self):
        r = np.hypot(*(np.mgrid[:240, :240] - np.array([[[60]], [[60]]])))
        a = 900 * np.exp(-4 * np.log(2) * (r / 4.1) ** 2)
        a += np.minimum(
            9000 * np.exp(-4 * np.log(2) * (np.roll(r, (120, 120), (0, 1)) / 4.1) ** 2), 800
        )
        m = matched.saturated(a.astype("f4"))
        self.assertEqual(m[60, 60], 0)
        self.assertEqual(m[180, 180], 1)

    def test_noise_maps_follow_the_restoration(self):
        rng = np.random.default_rng(2)
        a = denoise.gauss(rng.normal(size=(480, 480)).astype("f4"), 1.2)
        w = np.full(a.shape, 100, "f4")
        maps, _ = denoise.noise_maps(a, w)
        b = matched.restore(a, matched.design(star(4.0)), np.ones(a.shape, "f4"))
        fresh, _ = denoise.noise_maps(b, w)
        for x, y in zip(matched.updated_maps(a, b, maps)[:4], fresh):
            self.assertAlmostEqual(float(np.median(x) / np.median(y)), 1, delta=0.1)

    def test_ring_floor_spares_dark_lanes(self):
        a = np.full((200, 200), 10, "f4")
        a[:100] += (
            200 * np.exp(-4 * np.log(2) * (np.hypot(*(np.mgrid[:100, :200] - 50)) / 3.5) ** 2)
        ).astype("f4")
        x = np.arange(200)
        a[120:180] -= (5 * np.exp(-(((x - 100) / 3.0) ** 2))).astype("f4")
        k, one = matched.design(star(4.1)), np.ones(a.shape, "f4")
        noise = np.full(a.shape, 0.03, "f4")
        free, held = matched.restore(a, k, one), matched.restore(a, k, one, noise)
        self.assertLess(free[:100].min(), 8)
        self.assertGreater(held[:100].min(), 9)
        np.testing.assert_allclose(held[130:170, 100], free[130:170, 100], atol=1e-3)
        self.assertLess(held[150, 100], a[150, 100] - 0.5)

    def test_kept_grain_loses_the_gain(self):
        rng = np.random.default_rng(4)
        a = denoise.gauss(rng.normal(size=(300, 300)).astype("f4"), 1.2)
        k = matched.design(star(4.0))
        b = matched.restore(a, k, np.ones(a.shape, "f4"))
        self.assertGreater(b.std(), 1.2 * a.std())
        self.assertAlmostEqual(float(matched.natural(b, k).std() / a.std()), 1, delta=0.05)
        # Grain that was never sharpened must pass unchanged.
        np.testing.assert_array_equal(matched.natural(a, k, np.zeros(a.shape, "f4")), a)


class OuterPlane(unittest.TestCase):
    def test_robust_plane(self):
        x, y = np.mgrid[90:2700:128, 90:1900:128].reshape(2, -1)
        p = [0.1, -0.2, 5]
        t = np.column_stack([x, y, np.sign(y - 920), sky.plane(p, x, y)])
        t[0, -1] += 10
        np.testing.assert_allclose(sky.fit_plane(t), p, atol=1e-6)
        with self.assertRaises(ValueError):
            sky.fit_plane(t[x == 90])

    def test_native_mask_and_negative_values(self):
        ref = WCS(naxis=2)
        ref.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        ref.wcs.crval = [10, -22]
        ref.wcs.crpix = [50, 60]
        ref.wcs.cdelt = [-0.00003, 0.00003]
        native = ref.deepcopy()
        native.wcs.crpix += [10, 20]
        hdr = native.to_header()
        hdr["COLTRIAL"] = True
        hdr["BUNIT"] = "MJy/sr"
        z = np.full((128, 128), 5, dtype="f4")
        z[:4] = np.nan
        z[64, 64] = 6
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.fits"
            out = Path(tmp) / "out.fits"
            fits.HDUList(
                [
                    fits.PrimaryHDU(z, hdr),
                    fits.ImageHDU(np.isfinite(z).astype("u1"), name="FOOTPRINT"),
                ]
            ).writeto(path)
            p = [1, 0, 6.55]
            flat = sky.subtract_plane(path, out, p, ref)
            self.assertLess(flat[12, 120], 0)
            self.assertTrue(np.isnan(flat[:4]).all())
            self.assertAlmostEqual(flat[64, 64], 6 - sky.plane(p, 54, 44), places=5)
            np.testing.assert_equal(fits.getdata(path), z)


class DetectorPattern(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        y, x = np.mgrid[:64, :60]
        self.p = 0.2 * np.sin(x / 9) + 0.1 * np.cos(y / 14)
        self.p -= self.p.mean()

    def test_solve_with_gaps_and_outliers(self):
        level = self.rng.normal(size=48)
        common = self.rng.normal(size=900)
        d = level[:, None] + common + self.rng.normal(0, 0.01, (48, 900))
        d[self.rng.random(d.shape) < 0.5] = np.nan
        d[3, :40] += 5
        got, c = sky.solve(d)
        np.testing.assert_allclose(got - got.mean(), level - level.mean(), atol=0.01)
        np.testing.assert_allclose(c, common - common.mean(), atol=0.03)

    def test_repeated_pattern_removed_but_one_visit_kept(self):
        d = self.p + self.rng.normal(0, 0.005, (48, 64, 60)) + VISIT[:, None, None]
        y, x = np.mgrid[:64, :60]
        blob = 0.1 * np.exp(-0.5 * ((x - 30) ** 2 + (y - 30) ** 2) / 36)
        d[VISIT == 2] += blob
        p, n = sky.crossfit(d, VISIT)
        self.assertEqual(p.shape, (8, 64, 60))
        self.assertTrue((n == 7).all())
        inner = np.s_[6:-6, 6:-6]
        mean = d[VISIT == 2].mean(0) - p[2]
        mean -= np.median(mean)
        self.assertLess(np.std((mean - blob)[inner]), 0.01)

    def test_levels_join_unequal_exposures(self):
        scene = np.zeros(400)
        scene[200:] = 1.5
        offsets = np.linspace(-1, 1, 48)
        d = np.tile(scene, (48, 1)) + offsets[:, None]
        d[VISIT == 1, :200] = np.nan  # no blank sky, tied by shared bright cells
        blank = np.arange(400) < 200
        got = sky.levels(d, blank, np.ones(400, bool))
        np.testing.assert_allclose(got, offsets, atol=1e-3)

    def test_fill_and_sampling(self):
        z = self.p.astype("f4")
        z[20:26] = np.nan
        self.assertTrue(np.isfinite(sky.fill(z)).all())
        ramp = np.tile(np.arange(60, dtype="f4"), (64, 1))
        pos = np.array([[[(sky.BIN - 1) / 2 + 5 * sky.BIN]], [[100.0]]])
        self.assertAlmostEqual(float(sky.at(ramp, pos)[0, 0]), 5, places=5)

    def test_write_keeps_footprint_sign_and_sum(self):
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.wcs.cdelt = [-3e-5, 3e-5]
        z = np.full((40, 50), 0.2, "f4")
        z[:5] = np.nan
        z[8, 8] = -3
        h = w.to_header()
        h["BUNIT"], h["COLTRIAL"] = "MJy/sr", True
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            foot = fits.ImageHDU(np.isfinite(z).astype("u1"), name="FOOTPRINT")
            fits.HDUList([fits.PrimaryHDU(z, h), foot]).writeto(root / "columns.fits")
            out = root / "a.fits"
            sky.write_pattern(
                root / "columns.fits", np.full(z.shape, 0.5, "f4"), np.zeros((8, 2, 2)), out
            )
            with fits.open(out) as f:
                self.assertEqual(f[0].header["BGTYPE"], "DETPAT")
                np.testing.assert_equal(np.isfinite(f[0].data), np.isfinite(z))
                self.assertAlmostEqual(float(f[0].data[8, 8]), -3.5, places=5)


def mad(x):
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def high(a, sl):
    y, x = sl
    pad = np.s_[max(0, y.start - 16) : y.stop + 16, max(0, x.start - 16) : x.stop + 16]
    v = a[pad]
    d = v - denoise.gauss(v, 4)
    oy, ox = y.start - pad[0].start, x.start - pad[1].start
    return mad(d[oy : oy + y.stop - y.start, ox : ox + x.stop - x.start])


def aperture(cut, radius=4):
    r = cut.shape[0] // 2
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    d = np.hypot(yy, xx)
    return float(np.sum(cut[d <= radius]) - np.sum(d <= radius) * np.median(cut[d >= 6]))


class Denoise(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.weight = np.full((480, 480), 100.0, "f4")
        self.weight[:, 240:] = 6.25
        self.noise = denoise.gauss(rng.normal(size=self.weight.shape).astype("f4"), 1.2)
        self.noise /= self.noise.std() * np.sqrt(self.weight)
        self.left = np.s_[60:420, 60:180]
        self.right = np.s_[60:420, 300:420]

    def test_starlet_is_exact_and_signed(self):
        a = self.noise - 2
        planes, rest = denoise.starlet(a)
        np.testing.assert_allclose(sum(planes) + rest, a, atol=1e-5)

    def test_unit_scaling_reverses(self):
        a = np.array([[-3.0, 0.0], [0.25, 4000.0]], "f4")
        unit, lo, span = denoise.to_unit(a)
        self.assertTrue(unit.min() > 0 and unit.max() < 1)
        np.testing.assert_allclose(unit * span + lo, a, atol=1e-3)

    def test_strength_follows_weight(self):
        maps, _ = denoise.noise_maps(self.noise - 0.7, self.weight)
        self.assertGreater(np.median(maps[0][self.right]), 3 * np.median(maps[0][self.left]))
        level = float(np.median(maps[0][self.left]))
        z = denoise.multiscale(self.noise - 0.7, maps, 0.12, level)
        before = [high(self.noise, s) for s in (self.left, self.right)]
        after = [high(z, s) for s in (self.left, self.right)]
        self.assertGreater(after[0], 0.85 * before[0])
        self.assertLess(after[1], 0.45 * before[1])
        self.assertAlmostEqual(float(z.mean()), float(self.noise.mean() - 0.7), delta=2e-3)

    def test_bright_source_survives(self):
        a = self.noise.copy()
        yy, xx = np.mgrid[:480, :480]
        a += 20 * denoise.psf(yy - 200, xx - 360).astype("f4")
        maps, _ = denoise.noise_maps(a, self.weight)
        z = denoise.multiscale(a, maps)
        cut = np.s_[193:208, 353:368]
        self.assertAlmostEqual(aperture(z[cut]) / aperture(a[cut]), 1, delta=0.03)
        self.assertAlmostEqual(denoise.fit(z[cut])[0], 4.2, delta=0.15)

    def test_mesh_finds_only_the_two_pixel_pattern(self):
        yy, xx = np.mgrid[:120, :120]
        star = 30 * denoise.psf(yy - 60, xx - 60).astype("f4")
        pattern = 0.4 * (-1.0) ** (xx + yy)
        found = denoise.mesh((star + pattern).astype("f4"))
        np.testing.assert_allclose(found[20:-20, 20:-20], pattern[20:-20, 20:-20], atol=0.02)

    def test_blend_leaves_quiet_pixels(self):
        maps, _ = denoise.noise_maps(self.noise, self.weight)
        level = 1.3 * float(np.median(maps[0][self.left]))
        z = denoise.blend(self.noise, np.zeros_like(self.noise), maps, level)
        np.testing.assert_allclose(z[self.left], self.noise[self.left], atol=0.03)
        self.assertLess(z[self.right].std(), 0.5 * self.noise[self.right].std())

    def test_fill_keeps_observed_pixels(self):
        a = np.full((60, 60), -0.4, "f4")
        a[20:24, 30:33] = np.nan
        z, ok = denoise.fill(a)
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
            z = denoise.graxpert(a, Path(t), "x", str(run))
            np.testing.assert_allclose(z, a, atol=1e-5)


class Gaps(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:80, :80]
        self.sky = (50 * np.exp(-((x - 40) ** 2 + (y - 40) ** 2) / 60)).astype("f4")

    def test_enclosed_gap_is_restored_with_the_rim_offset(self):
        a = self.sky - 0.3
        want = a.copy()
        a[36:44, 37:45] = np.nan
        out, marker, rows = repair.fill(a, self.sky)
        np.testing.assert_allclose(out, want, atol=1e-4)
        self.assertEqual(marker.sum(), 64)
        self.assertAlmostEqual(rows[0]["offset"], -0.3, places=4)

    def test_crown_continues_a_bright_core(self):
        a = self.sky + 1.0
        hole = np.zeros(a.shape, bool)
        hole[37:44, 37:44] = True
        out = repair.crown(np.where(hole, np.nan, a), hole)
        np.testing.assert_allclose(out[hole], a[hole], rtol=0.05)
        np.testing.assert_array_equal(out[~hole], a[~hole])

    def test_open_edges_stay_empty(self):
        a = self.sky.copy()
        a[:10] = np.nan
        out, marker, _ = repair.fill(a, self.sky)
        self.assertTrue(np.isnan(out[:10]).all())
        self.assertFalse(marker.any())


def picture(shape=(320, 400), seed=1):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[: shape[0], : shape[1]]
    v = 0.4 + 0.3 * np.sin(x / 60) * np.cos(y / 45)
    for _ in range(25):
        a, b, f = (
            rng.uniform(20, shape[1] - 20),
            rng.uniform(20, shape[0] - 20),
            rng.uniform(0.3, 2),
        )
        v += f * np.exp(-((x - a) ** 2 + (y - b) ** 2) / 6)
    return v.astype("f4"), rng


class Defects(unittest.TestCase):
    def test_repair_changes_only_marked_pixels(self):
        image, _ = picture()
        fix, alpha, code = image + 1, np.zeros_like(image), np.zeros(image.shape, "u1")
        alpha[10:14, 20:30], code[10:14, 20:30] = 1, 2
        less = np.zeros_like(image)
        less[50, 60:70] = 0.25
        dirty = image.copy()
        dirty[11, 22] = np.nan
        with tempfile.TemporaryDirectory() as folder:
            repair.save(Path(folder), "F555W", fix, alpha, code, {}, less)
            out = repair.repair(dirty, "F555W", folder)
        used = (alpha > 0) | (less > 0)
        np.testing.assert_array_equal(out[~used], image[~used])
        np.testing.assert_allclose(out[alpha > 0], fix[alpha > 0])
        np.testing.assert_allclose(out[less > 0], image[less > 0] - 0.25)
        self.assertTrue(np.isnan(dirty[11, 22]))

    def test_cover_joins_without_a_step_and_removes_a_bright_rim(self):
        v, rng = picture()
        i = 0.7 * v + 0.1
        true = 0.8 * v + 0.2 * i + 0.05
        blue = true + rng.normal(0, 0.02, v.shape).astype("f4")
        y, x = np.indices(v.shape)
        inside = y < 250 - 0.2 * x
        depth = repair.distance(inside)
        blue += np.where(depth < 6, 0.5, 0)
        out, share, _ = repair.cover(np.where(inside, blue, np.nan).astype("f4"), v, i, (6, 26))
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
        self.assertAlmostEqual(float(repair.neighbors(a, w)[20, 20]), 1, places=4)

    def test_enclosed_ignores_the_frame_edge(self):
        gap = np.zeros((40, 40), bool)
        gap[:5, :5] = gap[20:23, 20:23] = True
        found = repair.enclosed(gap)
        self.assertFalse(found[:5, :5].any())
        self.assertTrue(found[20:23, 20:23].all())

    def test_spike_model_follows_the_line(self):
        rng = np.random.default_rng(3)
        n = rng.normal(0, 0.05, (120, 300)).astype("f4")
        y, x = np.indices(n.shape)
        dist = (y - (90 - 0.2 * x)) / np.hypot(1, 0.2)
        line = 0.5 * np.exp(-(dist**2) / 4)
        w = np.ones_like(n)
        model = groups.spike(n + line, n, w, w, (0, 90), (299, 90 - 0.2 * 299))
        self.assertLess(np.abs(model - line)[:, 80:280].max(), 0.08)
        self.assertEqual(float(model[np.abs(dist) > 10].max()), 0)

    def test_compare_takes_hot_pixels_but_keeps_sources(self):
        base, rng = picture((200, 260), 5)
        a = base + rng.normal(0, 0.02, base.shape).astype("f4")
        official = base - 4
        a[100:102, 130:132] += 3
        fix, code, _ = repair.compare(a, official.astype("f4"))
        self.assertTrue((code[100:102, 130:132] == 5).all())
        self.assertLess(np.abs(fix - base)[100:102, 130:132].max(), 0.2)
        np.testing.assert_array_equal(fix[code == 0], a[code == 0])
        self.assertLess((code > 0).mean(), 0.01)

    def test_quiet_protects_a_star_seen_in_the_second_band(self):
        rng = np.random.default_rng(2)
        y, x = np.indices((160, 160))
        other = rng.normal(0.2, 0.05, x.shape)
        other += np.exp(-((x - 60) ** 2 + (y - 70) ** 2) / 6)
        calm = repair.quiet(other.astype("f4"))
        self.assertFalse(calm[68:73, 58:63].any())
        self.assertGreater(calm.mean(), 0.9)

    def test_cores_keep_a_star_round(self):
        y, x = np.indices((60, 60))
        star = 100 * np.exp(-((x - 30) ** 2 + (y - 30) ** 2) / 12)
        hole = np.hypot(x - 30, y - 30) < 2
        a = np.where(hole, 0, star).astype("f4")
        done = repair.cores(a, hole)
        self.assertTrue(done[hole].all())
        np.testing.assert_allclose(a[hole], star[hole], rtol=0.05)


class Rims(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:80, :80]
        self.r = np.hypot(x - 40, y - 40)
        self.truth = (5 + 200 * np.exp(-((self.r / 5) ** 2))).astype("f4")
        self.marker = (self.r < 4).astype("uint8")
        self.a = self.truth + 1
        self.a[(self.r >= 4) & (self.r < 6)] *= 0.6

    def test_dimmed_rim_is_restored(self):
        out, changed = repair.mend(self.a, self.marker, self.truth)
        np.testing.assert_allclose(out[self.r < 6], self.truth[self.r < 6] + 1, rtol=0.06)
        np.testing.assert_array_equal(out[~changed], self.a[~changed])
        self.assertFalse(changed[self.r > 15.5].any())

    def test_estimated_core_is_left_alone(self):
        self.marker[40, 40] = 2
        out, changed = repair.mend(self.a, self.marker, self.truth)
        self.assertFalse(changed.any())
        np.testing.assert_array_equal(out, self.a)


def tan(scale, crpix):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [94.1, -21.37]
    w.wcs.cdelt = [-scale / 3600, scale / 3600]
    w.wcs.crpix = crpix
    return w


class Resample(unittest.TestCase):
    def test_signed_plane_and_gap_survive(self):
        y, x = np.mgrid[:60, :60]
        a = (0.02 * (x - 30) - 0.01 * (y - 30)).astype("f4")
        a[20:24, 20:24] = np.nan
        src, ref = tan(0.10, [31, 31]), tan(0.05, [51, 51])
        out = repair.resample(a, src, ref, (101, 101), (0, 0))
        v, u = np.mgrid[:101, :101]
        want = 0.02 * (u - 50) / 2 - 0.01 * (v - 50) / 2
        ok = np.isfinite(out)
        self.assertLess(out[ok].min(), 0)
        self.assertFalse(ok[32:36, 32:36].any())
        far = ok & (np.hypot(u - 33, v - 33) > 14)
        np.testing.assert_allclose(out[far], want[far], atol=2e-3)

    def test_shift_moves_the_source(self):
        a = np.zeros((60, 60), "f4")
        a[30, 30] = 1
        w = tan(0.05, [31, 31])
        out = repair.resample(a, w, w, (60, 60), (3, -2))
        self.assertEqual(np.unravel_index(np.nanargmax(out), out.shape), (32, 27))


LAYOUT = chipsky.Layout(
    shape=(2812, 5000),
    chips=tuple(f"{p}_{c}" for p in ("01", "02", "03") for c in (2, 3, 4)),
    tilted="01_4",
    turn=np.eye(2),
    offset=np.zeros(2),
    layers=None,
    rows=[],
    groups=None,
)


def scene(seed=3):
    """Two pointings of tilted chips over one smooth sky, with known terms."""
    rng = np.random.default_rng(seed)
    y, x = np.indices(LAYOUT.grid).astype("f4")
    uv, f5 = 1.5 + np.sin(x / 17) + np.cos(y / 13), 0.2 + 0.1 * np.sin(x / 9 + y / 21)
    d = {"uv": uv, "f5": f5, "clean": np.ones(LAYOUT.grid, bool)}
    form = np.array([-0.08, -0.12, 0.03])
    for i, k in enumerate(LAYOUT.chips):
        cx, cy = 40 + 45 * (i % 4), 40 + 28 * (i // 4)
        u, v = (x - cx) / 38, (y - cy) / 38
        pos = np.stack([v, -u] if i % 2 else [u, v])
        d[k + "_uv"] = pos.astype("f4")
        z = 0.02 * uv + 0.2 * f5 + chipsky.shape(LAYOUT, k, pos) @ form
        z += rng.normal(0, 0.08, LAYOUT.grid)
        d[k] = np.where(abs(pos).max(0) < 1, z, np.nan)
    return d, form


class ChipSky(unittest.TestCase):
    def test_recovers_terms_and_ignores_missing_level(self):
        d, form = scene()
        _, got, level = chipsky.fit(LAYOUT, d)
        np.testing.assert_allclose(got, form, atol=0.02)
        self.assertLess(max(map(abs, level.values())), 0.03)

    def test_plane_belongs_to_one_chip(self):
        pos = np.stack([np.full((2, 2), 0.5), np.full((2, 2), -0.25)])
        self.assertTrue((chipsky.shape(LAYOUT, "02_3", pos)[..., 1:] == 0).all())
        np.testing.assert_allclose(
            chipsky.shape(LAYOUT, LAYOUT.tilted, pos)[0, 0, 1:], [0.5, -0.25]
        )

    def test_pairs_need_both_chips(self):
        d, _ = scene()
        for a, b, ok in chipsky.pairs(LAYOUT, d, np.ones(LAYOUT.grid, bool)):
            self.assertTrue(np.isfinite(d[a][ok] + d[b][ok]).all())

    def test_field_is_a_weighted_mean_and_zero_outside(self):
        d = {k + "_uv": np.zeros((2, *LAYOUT.grid), "f4") for k in LAYOUT.chips}
        level = {k: 0.0 for k in LAYOUT.chips} | {"01_2": 0.3, "02_2": -0.1}
        sl = np.s_[100:300, 200:500]
        w = np.ones((200, 300), "f4")
        rows = [("01_2", sl, 3 * w), ("02_2", sl, w)]
        with mock.patch.object(chipsky, "weights", return_value=rows):
            cor, den, _ = chipsky.field(LAYOUT, d, np.zeros(3), level)
        np.testing.assert_allclose(cor[sl], 0.2, atol=1e-6)
        self.assertEqual(float(abs(cor[den == 0]).max()), 0)


def flat_field():
    a = np.random.default_rng(4).normal(1, 0.01, (90, 90)).astype("f4")
    a[30:33, 40:43] = np.nan
    return a


class Helpers(unittest.TestCase):
    def test_specks_replace_a_hot_pixel_and_a_gap(self):
        a, w = flat_field(), np.ones((90, 90), "f4")
        a[60, 60] = 50
        out, low = repair.specks(a, w, np.ones(a.shape, bool))
        self.assertTrue(low[60, 60] and low[31, 41])
        np.testing.assert_allclose(out, 1, atol=0.06)

    def test_removed_grain_drops_spikes_and_unused_pixels(self):
        rng = np.random.default_rng(1)
        noise = rng.normal(0, 0.1, (200, 200))
        noise[50, 50] = 30
        use = np.ones(noise.shape, bool)
        use[:20] = False
        g = denoise.removed_grain(noise + 4, np.full(noise.shape, 4.0), use)
        self.assertEqual(g[50, 50], 0)
        self.assertFalse(g[:20].any())
        np.testing.assert_allclose(g[100:150], noise[100:150], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
