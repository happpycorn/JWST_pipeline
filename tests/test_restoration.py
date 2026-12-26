"""Numerical and FITS tests for the two per-band display restoration paths."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

from Toolkit.__main__ import parser, run
from Toolkit.restoration import design, restore_block, star_weight, statistics, trusted


def gaussian():
    y, x = np.mgrid[-18:19, -18:19]
    psf = np.exp(-(x * x + y * y) / 8)
    return (psf / psf.sum()).astype("f")


class RestorationTest(unittest.TestCase):
    def test_dc_and_gap_protection(self):
        plane = np.full((155, 133), 7, dtype="f")
        plane[75, 62] = np.nan
        plane[90, 70] = 23
        for mode in ("A", "B"):
            kernel = design(gaussian(), mode)
            self.assertEqual(kernel.shape, (53, 53))
            self.assertAlmostEqual(kernel.sum(dtype="d"), 0, places=6)
            trial = restore_block(plane, kernel, 0.2, 7)
            self.assertTrue(np.isnan(trial[75, 62]))
            self.assertEqual(trial[90, 70], 23)
            np.testing.assert_allclose(trial[:32], 7, atol=1e-6)

    def test_reject_invalid_psfs_and_undersampled_field(self):
        for p in (np.zeros((37, 37)), np.ones((32, 32)), np.roll(gaussian(), 1, axis=0)):
            with self.assertRaises(ValueError):
                design(p, "A")
        with self.assertRaisesRegex(ValueError, "tiles"):
            statistics(np.ones((128, 256), dtype="f"))

    def test_command_matches_untiled_reference_and_preserves_footprint(self):
        rng = np.random.default_rng(10)
        image = rng.normal(3, 0.5, (1300, 109)).astype("f")
        mask = np.ones_like(image, dtype="uint8")
        mask[645, 65] = 0
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            band, bank = base / "band.fits", base / "psf.fits"
            hdr = fits.Header(dict(ROWORDER="BOTTOM-UP", FILTER="F212N", BUNIT="relative"))
            fits.HDUList(
                [fits.PrimaryHDU(image, hdr), fits.ImageHDU(mask, name="FOOTPRINT")]
            ).writeto(band)
            fits.writeto(
                bank,
                np.stack([gaussian(), gaussian()]),
                fits.Header(dict(BAND1="F115W", BAND2="F212N")),
            )
            image[mask == 0] = np.nan
            for mode in ("A", "B"):
                dest = base / f"{mode}.fits"
                args = parser().parse_args(
                    [
                        "restore",
                        str(band),
                        "--psf",
                        str(bank),
                        "--mode",
                        mode,
                        "--band",
                        "F212N",
                        "--noise",
                        "0.12",
                        "--mid",
                        "3",
                        "-o",
                        str(dest),
                    ]
                )
                run(args)
                expected = restore_block(image[::-1].copy(), design(gaussian(), mode), 0.12, 3)
                with fits.open(dest) as product:
                    self.assertEqual(product[0].header["R53MODE"], mode)
                    self.assertEqual(product[0].header["R53BAND"], "F212N")
                    self.assertEqual(product[0].header["BUNIT"], "relative")
                    np.testing.assert_allclose(product[0].data, expected[::-1], atol=1e-6)
                    np.testing.assert_array_equal(product["FOOTPRINT"].data, mask)
                args.band = "F115W"
                args.output = base / "wrong.fits"
                with self.assertRaisesRegex(ValueError, "filter"):
                    run(args)
                self.assertFalse(args.output.exists())

    def test_faint_tiles(self):
        rng = np.random.default_rng(100)
        noise, mid = statistics(rng.normal(4, 0.5, (1500, 1500)).astype("f"))
        self.assertGreater(noise, 0)
        self.assertAlmostEqual(mid, 4, delta=0.05)


class TrustTest(unittest.TestCase):
    def test_stars_get_no_correction_and_cloud_keeps_it(self):
        w = star_weight((120, 160), [(50, 60)])
        self.assertEqual((w[60, 50], w[60, 50 + 11 - 1], w[60, 120]), (0, 0, 1))
        self.assertTrue((np.diff(w[60, 50:100]) >= 0).all())
        before = np.zeros((120, 160), "f4")
        wide = np.tile(np.sin(np.arange(160) * 2 * np.pi / 12), (120, 1)).astype("f4")
        out = trusted(before, wide, w)
        self.assertGreater(abs(out[:, 100:150]).max(), 0.85)
        self.assertEqual(out[60, 50], 0)

    def test_finest_scale_is_dropped_and_gaps_stay(self):
        before = np.ones((60, 60), "f4")
        before[:, :5] = np.nan
        y, x = np.mgrid[:60, :60]
        after = before + (-1.0) ** (x + y)
        out = trusted(before, after, np.ones((60, 60), "f4"))
        np.testing.assert_array_equal(np.isnan(out), np.isnan(before))
        self.assertLess(abs(out[10:50, 15:50] - 1).max(), 0.05)
