import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

from Toolkit import seams


def scene(steps):
    """A 126-cell field of three stacked footprints with a compact bright source."""
    rng = np.random.default_rng(1)
    y, x = np.mgrid[:126, :126]
    sky = 0.5 + 0.02 * np.sin(x / 30)
    source = np.exp(-((x - 60) ** 2 + (y - 62) ** 2) / 200)
    reference = (sky + source + rng.normal(0, 0.002, x.shape)).astype("f")
    offset = np.repeat(steps, 42)[:, None] * np.ones(126)
    band = (reference + 0.5 * source + offset + rng.normal(0, 0.002, x.shape)).astype("f")
    poly = [
        np.array([[-0.5, a - 0.5], [125.5, a - 0.5], [125.5, a + 41.5], [-0.5, a + 41.5]])
        for a in (0, 42, 84)
    ]
    return band, reference, poly, offset, source


class SeamTests(unittest.TestCase):
    def test_offsets_are_recovered_and_the_source_is_kept(self):
        band, reference, poly, offset, source = scene([0.0, 0.04, -0.03])
        valid = np.ones(band.shape, bool)
        corr, _, _, _, report = seams.fit(band, reference, poly, valid)
        inner = np.r_[6:36, 48:78, 90:120]
        error = (corr - offset)[inner]
        self.assertLess(np.std(error), 0.004)
        before, after = report["block_P90_P10_before_after"]
        self.assertLess(after, 0.4 * before)
        self.assertGreater(report["edge_ratio_vertical_horizontal"][0], 0.7)
        # A bright source in one footprint must not be taken for part of its offset.
        self.assertLess(abs(corr[62, 60] - corr[62, 5]), 0.004)

    def test_smooth_structure_gives_a_low_edge_ratio(self):
        y, x = np.mgrid[:120, :120]
        smooth = y / 1000.0
        stairs = (y // 40) * 0.04
        good = np.ones(y.shape, bool)
        good[:6] = good[:, :6] = False
        self.assertLess(seams.edge_ratio(smooth, stairs, good)[0], 0.2)
        self.assertAlmostEqual(seams.edge_ratio(stairs, stairs, good)[0], 1)

    def test_blocks_become_medians_and_keep_coverage(self):
        data = np.arange(32 * 48, dtype="f").reshape(32, 48)
        data[:16, :16] = np.nan
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.fits"
            header = fits.Header(
                {"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CDELT1": -1e-5, "CDELT2": 1e-5}
            )
            fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(data, header, name="DISPLAY")]).writeto(
                path
            )
            median, coverage, wcs = seams.sample(path)
        self.assertEqual(median.shape, (2, 3))
        self.assertEqual(coverage[0, 0], 0)
        self.assertAlmostEqual(float(median[1, 2]), float(np.median(data[16:, 32:])))
        self.assertAlmostEqual(wcs.wcs.cdelt[1], 1.6e-4)

    def test_upsampling_keeps_a_constant_and_the_shape(self):
        full = seams.upsample(np.full((4, 5), 0.25, "f"), (70, 85))
        self.assertEqual(full.shape, (70, 85))
        np.testing.assert_allclose(full, 0.25)


if __name__ == "__main__":
    unittest.main()
