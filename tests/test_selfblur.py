import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.io import fits

from telescopes.jwst import destripe_selfblur
from telescopes.jwst.destripe_selfblur import _process_detector


class SelfBlurIdempotenceTests(unittest.TestCase):
    @staticmethod
    def _write_slice(path, complete=False):
        header = fits.Header()
        if complete:
            header["SBLUR"] = True
        data = np.arange(64, dtype=np.float32).reshape(8, 8)
        primary = fits.PrimaryHDU()
        primary.header["FILTER"] = "F100"
        fits.HDUList([primary, fits.ImageHDU(data, header)]).writeto(path)

    def test_completed_group_is_not_processed_twice(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "slice.fits"
            self._write_slice(path)

            self.assertTrue(_process_detector({0: path}, sigma=1.0, min_pix=1))
            with fits.open(path) as hdul:
                after_first = hdul[1].data.copy()
                self.assertTrue(hdul[1].header["SBLUR"])

            self.assertFalse(_process_detector({0: path}, sigma=1.0, min_pix=1))
            with fits.open(path) as hdul:
                np.testing.assert_array_equal(hdul[1].data, after_first)

    def test_partial_group_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "amp0.fits"
            second = Path(tmp) / "amp1.fits"
            self._write_slice(first, complete=True)
            self._write_slice(second, complete=False)

            with self.assertRaisesRegex(RuntimeError, "部分切片"):
                _process_detector({0: first, 1: second}, sigma=1.0, min_pix=1)

    def test_completed_slices_resume_missing_coadd_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = root / "Target" / "F100" / "04_stage3"
            stage.mkdir(parents=True)
            slice_path = stage / "slice_tweakreg.fits"
            self._write_slice(slice_path, complete=True)
            coadd = stage / "Target_F100_final_i2d.fits"
            fits.writeto(coadd, np.ones((8, 8), dtype=np.float32))

            with (
                patch.object(destripe_selfblur, "ROOT_DIR", root),
                patch.object(destripe_selfblur, "_custom_median_coadd") as mosaic,
            ):
                result = destripe_selfblur.run_selfblur_refine(
                    "Target", {"filter": "F100"}
                )

            self.assertTrue(result)
            mosaic.assert_called_once()
            with fits.open(coadd) as hdul:
                self.assertTrue(hdul[0].header["SBLUR"])


if __name__ == "__main__":
    unittest.main()
