import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.io import fits

from telescopes.jwst import destripe_selfblur
from telescopes.jwst.miri_selfblur import miri_offsets


class TestMiriColumns(unittest.TestCase):
    @staticmethod
    def detector():
        rng = np.random.default_rng(6553)
        y, x = np.mgrid[:512, :384]
        galaxy = 10 * np.exp(-((x - 190) ** 2 + (y - 260) ** 2) / 3100)
        signal = -3 + 0.001 * y + 0.0003 * x + galaxy
        noise = rng.normal(0, 0.05, x.shape)
        stripe = rng.normal(0, 0.2, x.shape[1])
        return signal + noise, stripe

    def test_stripes_and_unsupported_columns(self):
        clean, stripe = self.detector()
        bad = np.zeros_like(clean, bool)
        bad[:, :42] = True
        bad[:420, 100] = True
        dirty = clean + stripe
        dirty[bad] = 8000
        delta, score = miri_offsets(dirty, bad)
        self.assertGreater(score, 0.85)
        self.assertTrue(np.all(delta[:42] == 0))
        self.assertEqual(delta[100], 0)
        self.assertAlmostEqual(delta.mean(), 0.0, places=6)
        self.assertLess(np.std((dirty - delta - clean)[~bad]), 0.065)

    def test_skip_without_support_or_repeatability(self):
        clean, _ = self.detector()
        for mask in (np.ones_like(clean, bool), np.zeros_like(clean, bool)):
            offsets, score = miri_offsets(clean, mask)
            self.assertLessEqual(score, 0.2)
            self.assertFalse(offsets.any())

    def test_miri_dispatch_and_resume(self):
        clean, stripe = self.detector()
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp) / "obj/F770W/04_stage3"
            stage.mkdir(parents=True)
            p = stage / "test_tweakreg.fits"
            data = (clean + stripe).astype("f4")
            data[1, 2] = np.nan
            dq = np.zeros(data.shape, "u4")
            dq[10, 100] = 2
            ph = fits.PrimaryHDU()
            ph.header["EXP_TYPE"] = "MIR_IMAGE"
            ph.header["FILTER"] = "F770W"
            fits.HDUList(
                [ph, fits.ImageHDU(data, name="SCI"), fits.ImageHDU(dq, name="DQ")]
            ).writeto(p)
            final = stage / "obj_F770W_final_i2d.fits"
            fits.writeto(final, data)
            task = {"filter": "F770W", "instrument": "MIRI/IMAGE"}
            with (
                patch.object(destripe_selfblur, "ROOT_DIR", Path(tmp)),
                patch.object(destripe_selfblur, "_custom_median_coadd") as stack,
            ):
                self.assertFalse(destripe_selfblur.run_selfblur_refine("obj", task))
                stack.assert_not_called()
                task["miri_selfblur"] = "columns"
                self.assertTrue(destripe_selfblur.run_selfblur_refine("obj", task))
                with fits.open(p) as h:
                    self.assertTrue(h["SCI"].header["SBAPPLY"])
                    self.assertEqual(h["SCI"].header["SBAXIS"], "COLUMN")
                    after = h["SCI"].data.copy()
                    self.assertTrue(np.isnan(after[1, 2]))
                    self.assertEqual(data[10, 100], after[10, 100])
                    self.assertLess(np.nanstd(after - clean), 0.065)
                    np.testing.assert_array_equal(h["DQ"].data, dq)
                self.assertFalse(destripe_selfblur.run_selfblur_refine("obj", task))
                stack.assert_called_once()
                np.testing.assert_equal(after, fits.getdata(p, "SCI"))

    def test_refuse_double_correction(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.fits"
            for rate, legacy in ((True, False), (False, True)):
                primary = fits.PrimaryHDU()
                primary.header["EXP_TYPE"] = "MIR_IMAGE"
                primary.header["DESTRIPE"] = rate
                sci = fits.ImageHDU(np.ones((64, 64), "f4"), name="SCI")
                sci.header["SBLUR"] = legacy
                fits.HDUList([primary, sci]).writeto(p, overwrite=True)
                with self.assertRaises(ValueError):
                    destripe_selfblur._process_miri(p)
