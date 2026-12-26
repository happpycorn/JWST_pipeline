import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from skimage.transform import SimilarityTransform

from telescopes.jwst import alignment


class AlignmentUnitTests(unittest.TestCase):
    def test_outside_footprint_remains_nan(self):
        data = np.full((7, 7), np.nan)
        data[1:6, 1:6] = 2.0
        data[3, 3] = np.nan
        footprint = np.zeros((7, 7))
        footprint[1:6, 1:6] = 1.0
        footprint[3, 3] = 0.0

        result = alignment._fix_nans_and_edges(data, footprint, stddev=1)

        self.assertTrue(np.isnan(result[0, 0]))
        self.assertTrue(np.isfinite(result[3, 3]))

    def test_legacy_zero_fill_is_still_explicitly_available(self):
        data = np.ones((5, 5), dtype=float)
        footprint = np.zeros((5, 5))
        footprint[1:4, 1:4] = 1.0

        result = alignment._fix_nans_and_edges(data, footprint, preserve_nan=False)

        self.assertEqual(result[0, 0], 0.0)
        self.assertEqual(result[2, 2], 1.0)

    def test_small_verified_transform_is_accepted(self):
        source = np.array([[10, 10], [20, 10], [10, 20], [20, 20]], dtype=float)
        transform = SimilarityTransform(translation=(1.0, -1.0))
        matches = (source, transform(source))

        accepted, diagnostics, reasons = alignment._validate_transform(
            transform, matches, (100, 100)
        )

        self.assertTrue(accepted, reasons)
        self.assertAlmostEqual(diagnostics["match_rms_pix"], 0.0)

    def test_large_transform_is_rejected(self):
        source = np.array([[10, 10], [20, 10], [10, 20], [20, 20]], dtype=float)
        transform = SimilarityTransform(translation=(20.0, 0.0))
        matches = (source, transform(source))

        accepted, _, reasons = alignment._validate_transform(transform, matches, (100, 100))

        self.assertFalse(accepted)
        self.assertTrue(any("最大位移" in reason for reason in reasons))


class AlignmentIntegrationTests(unittest.TestCase):
    @staticmethod
    def _write_stage3(root, target, filt, crval):
        stage = root / target / filt / "04_stage3"
        stage.mkdir(parents=True)
        wcs = WCS(naxis=2)
        wcs.wcs.crpix = [4.5, 4.5]
        wcs.wcs.cdelt = np.array([-0.00001, 0.00001])
        wcs.wcs.crval = crval
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        path = stage / f"{target}_{filt}_final_i2d.fits"
        fits.writeto(path, np.ones((8, 8), dtype=np.float32), wcs.to_header())
        return path

    def test_alignment_writes_manifest_and_footprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_stage3(root, "Target", "F100", [10.0, 20.0])
            self._write_stage3(root, "Target", "F200", [10.00002, 20.0])

            with patch.object(alignment, "ROOT_DIR", root):
                alignment.run_alignment("Target", filters=["F100", "F200"], refine=False)

            output = root / "Target" / "05_Aligned" / "aligned_F100.fits"
            with fits.open(output) as hdul:
                self.assertIn("FOOTPRINT", hdul)
                self.assertFalse(hdul[0].header["ALNREFIN"])
                self.assertTrue(hdul[0].header["ALNNAN"])
                self.assertEqual(hdul["FOOTPRINT"].data.dtype.kind, "u")

            manifest_path = root / "Target" / "05_Aligned" / "alignment_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["filters"], ["F100", "F200"])

    def test_stale_output_blocks_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_stage3(root, "Target", "F100", [10.0, 20.0])
            output_dir = root / "Target" / "05_Aligned"
            output_dir.mkdir()
            (output_dir / "aligned_OLD.fits").touch()

            with patch.object(alignment, "ROOT_DIR", root):
                with self.assertRaisesRegex(RuntimeError, "舊產品"):
                    alignment.run_alignment("Target", filters=["F100"], refine=False)

    def test_isolated_output_keeps_pre_repair_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_stage3(root, "Target", "F100", [10.0, 20.0])
            archived = root / "Target" / "05_Aligned"
            archived.mkdir()
            original = archived / "aligned_F100.fits"
            original.write_bytes(b"archived")

            output = root / "new-alignment"
            reprojected = np.ones((8, 8), dtype=float)
            coverage = np.ones_like(reprojected)
            reprojected[0, :] = np.nan
            coverage[0, :] = 0
            reprojected[3, 3] = np.nan
            reprojected[4, 4] = 0

            with (
                patch.object(alignment, "ROOT_DIR", root),
                patch.object(alignment, "reproject_interp", return_value=(reprojected, coverage)),
            ):
                alignment.run_alignment("Target", filters=["F100"], output_dir=output)
                with self.assertRaises(FileExistsError):
                    alignment.run_alignment("Target", filters=["F100"], output_dir=output)

            self.assertEqual(original.read_bytes(), b"archived")
            with fits.open(output / "aligned_F100.fits") as hdul:
                footprint = hdul["FOOTPRINT"]
                self.assertEqual(footprint.header["MASKTYPE"], "OBSERVED")
                self.assertTrue(np.isfinite(hdul[0].data[3, 3]))
                self.assertEqual(footprint.data[3, 3], 0)
                self.assertEqual(footprint.data[0, 3], 0)
                self.assertEqual(footprint.data[4, 4], 1)
            manifest = json.loads((output / "alignment_manifest.json").read_text())
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["outputs"], [str(output / "aligned_F100.fits")])


if __name__ == "__main__":
    unittest.main()
