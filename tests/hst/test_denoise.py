import unittest

import numpy as np

from telescopes.hst.denoise import compensate, reduce, scaled, wf_noise


class ReduceTest(unittest.TestCase):
    def test_signed_flat_field_and_holes(self):
        field = np.full((128, 128), -0.4, dtype="f4")
        field[60:64, 77:83] = np.nan
        valid = np.isfinite(field)
        zero = np.zeros_like(field)
        result = reduce(field, zero, zero, valid.astype("f4"))
        np.testing.assert_array_equal(np.isfinite(result), valid)
        np.testing.assert_allclose(result[valid], -0.4, atol=2e-6)

    def test_noise_reduction_and_peak(self):
        rng = np.random.default_rng(788)
        y, x = np.mgrid[-96:96, -96:96]
        peak = 30 * np.exp(-(x**2 + y**2) / 7.0)
        a = (peak + rng.normal(0, 0.5, peak.shape)).astype("f4")
        d = rng.normal(0, 0.5, peak.shape).astype("f4")
        result = reduce(a, d, np.zeros_like(a), np.ones_like(a), 0.82)
        self.assertLess(np.std(result[:42]), np.std(a[:42]) * 0.6)
        self.assertGreater(result[96, 96], 0.82 * a[96, 96])
        self.assertEqual(np.argmax(result), np.argmax(a))

    def test_reference_scale_ignores_pc(self):
        rows = [{"name": f"chip_{i}", "noise": i * 0.25} for i in range(1, 5)]
        self.assertEqual(wf_noise(rows, lambda name: name.endswith("_1")), 0.75)

    def test_signed_diffuse(self):
        a = np.full((160, 200), -0.6, dtype="f4")
        a[55:70, 70:90] = np.nan
        valid = np.isfinite(a)
        corrected = compensate(a, a + 0.11, valid.astype("f4"))
        np.testing.assert_array_equal(np.isfinite(corrected), valid)
        np.testing.assert_allclose(corrected[valid], -0.6, atol=1e-6)

    def test_scale_preserves_mask_and_flux_units(self):
        a = np.zeros((160, 200), "f4") - 0.8
        a[78:82, 30:34] = np.nan
        valid = np.isfinite(a)
        zero = np.zeros_like(a)
        z = scaled(a, zero, zero, valid.astype("f4"), 0.59, 0.82)
        np.testing.assert_array_equal(np.isfinite(z), valid)
        np.testing.assert_allclose(z[valid], -0.8, atol=1.0e-6)
