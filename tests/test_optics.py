import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import config  # noqa: F401  sets the CRDS paths before jwst is imported
from astropy.io import fits
from astropy.table import Table

from core import destripe_selfblur, downloader, mosaic
from core.optics import band_matches, select_band_files


def write(path, filt=None, pupil=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    hdu = fits.PrimaryHDU()
    if filt:
        hdu.header["FILTER"] = filt
    if pupil:
        hdu.header["PUPIL"] = pupil
    hdu.writeto(path)
    return str(path)


def names(paths):
    return sorted(Path(p).name for p in paths)


class BandMatchTests(unittest.TestCase):
    def test_header_pairs(self):
        cases = [
            ("F444W", "F444W", "CLEAR", True),
            ("F444W", "F444W", "F470N", False),
            ("F444W", "F444W", "F405N", False),
            ("F444W", "F356W", "CLEAR", False),
            ("F444W;F470N", "F444W", "F470N", True),
            ("F444W;F470N", "F444W", "CLEAR", False),
            ("F444W;F470N", "F444W", "F466N", False),
            ("F150W2;F162M", "F150W2", "F162M", True),
            ("F150W2;F162M", "F150W2", "F164N", False),
            ("F150W2", "F150W2", "F162M", False),
            ("F322W2;F323N", "F322W2", "F323N", True),
            ("F322W2", "F322W2", "F323N", False),
            ("F322W2", "F322W2", "CLEAR", True),
            ("F470N", "F444W", "F470N", True),
            ("F470N", "F444W", "CLEAR", False),
            ("F212N", "F212N", "CLEAR", True),
            ("F212N", "F212N", "WLP8", False),
            ("F770W", "F770W", None, True),
            ("F770W", "F1000W", None, False),
            ("Unknown", None, None, False),
        ]
        for band, filt, pupil, expected in cases:
            with self.subTest(band=band, filt=filt, pupil=pupil):
                self.assertIs(band_matches(band, filt, pupil), expected)

    def test_mast_strings(self):
        self.assertTrue(band_matches("F444W", "F444W"))
        self.assertFalse(band_matches("F444W", "F444W;F470N"))
        self.assertTrue(band_matches("F444W;F470N", "F470N;F444W"))
        self.assertTrue(band_matches("F470N", "F444W;F470N"))
        self.assertFalse(band_matches("F115W", "F115W;F277W"))


class PipelineGuardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = io.StringIO()

    def mixed(self, stage, suffix, band="F444W"):
        folder = self.root / "T" / band / stage
        write(folder / f"wide{suffix}", "F444W", "CLEAR")
        write(folder / f"narrow{suffix}", "F444W", "F470N")
        return folder

    def test_skipped_files_are_named_and_kept_on_disk(self):
        folder = self.mixed("04_stage3", "_tweakreg.fits")
        write(folder / "blank_tweakreg.fits")
        (folder / "broken_tweakreg.fits").write_bytes(b"not a FITS file")
        paths = sorted(str(p) for p in folder.iterdir())
        with redirect_stdout(self.log):
            kept = select_band_files(paths, "F444W")
        self.assertEqual(names(kept), ["wide_tweakreg.fits"])
        for text in ("narrow_tweakreg.fits", "PUPIL=F470N", "blank_tweakreg.fits",
                     "broken_tweakreg.fits"):
            self.assertIn(text, self.log.getvalue())
        self.assertEqual(sorted(str(p) for p in folder.iterdir()), paths)

    def test_miri_without_pupil_is_silent(self):
        path = write(self.root / "a_cal.fits", "F770W")
        with redirect_stdout(self.log):
            self.assertEqual(select_band_files([path], "F770W"), [path])
        self.assertEqual(self.log.getvalue(), "")

    def download(self, band):
        """MAST answers with both rows, and 01_raw already holds both kinds."""
        self.mixed("01_raw", "_uncal.fits", band)
        found = Table({"filters": ["F444W;F470N", "F444W"], "target_name": ["T", "T"]})
        with (
            patch.object(downloader, "ROOT_DIR", self.root),
            patch.object(downloader, "CROP_DEC_RANGE", None),
            patch.object(downloader, "EXCLUDE_FILE_PATTERNS", []),
            patch.object(downloader, "Observations") as mast,
            redirect_stdout(self.log),
        ):
            mast.query_criteria.return_value = found
            mast.filter_products.return_value = ["file"]
            files = downloader.download_uncal_data(
                "T", {"proposal_id": "1", "instrument": "NIRCAM/IMAGE", "filter": band}, {})
            asked = mast.get_product_list.call_args.args[0]
        return names(files), list(asked["filters"])

    def test_download_wide(self):
        self.assertEqual(self.download("F444W"), (["wide_uncal.fits"], ["F444W"]))

    def test_download_pair(self):
        self.assertEqual(self.download("F444W;F470N"),
                         (["narrow_uncal.fits"], ["F444W;F470N"]))

    def test_download_stops_without_an_exact_match(self):
        with (
            patch.object(downloader, "ROOT_DIR", self.root),
            patch.object(downloader, "Observations") as mast,
            redirect_stdout(self.log),
        ):
            mast.query_criteria.return_value = Table(
                {"filters": ["F444W;F470N"], "target_name": ["T"]})
            files = downloader.download_uncal_data(
                "T", {"proposal_id": "1", "instrument": "NIRCAM/IMAGE", "filter": "F444W"}, {})
            self.assertEqual(files, [])
            mast.download_products.assert_not_called()

    def stage3(self, band):
        """Returns the inputs given to TweakReg and to the coadd."""
        self.mixed("03_stage2", "_cal.fits", band)

        def tweakreg(*_):
            self.mixed("04_stage3", "_tweakreg.fits", band)

        with (
            patch.object(mosaic, "ROOT_DIR", self.root),
            patch.object(mosaic, "CROP_DEC_RANGE", None),
            patch.object(mosaic, "EXCLUDE_FILE_PATTERNS", []),
            patch.object(mosaic, "asn_from_list") as asn,
            patch.object(mosaic, "_run_forgiving_tweakreg", side_effect=tweakreg),
            patch.object(mosaic, "_custom_median_coadd") as coadd,
            redirect_stdout(self.log),
        ):
            asn.return_value.dump.return_value = ("", "{}")
            mosaic.run_stage_3("T", {"filter": band})
        return names(asn.call_args.args[0]), names(coadd.call_args.args[0])

    def test_stage3_wide(self):
        self.assertEqual(self.stage3("F444W"), (["wide_cal.fits"], ["wide_tweakreg.fits"]))

    def test_stage3_pair(self):
        self.assertEqual(self.stage3("F444W;F470N"),
                         (["narrow_cal.fits"], ["narrow_tweakreg.fits"]))

    def test_selfblur_neither_edits_nor_stacks_other_band(self):
        self.mixed("04_stage3", "_tweakreg.fits")
        with (
            patch.object(destripe_selfblur, "ROOT_DIR", self.root),
            patch.object(destripe_selfblur, "_process_detector", return_value=True) as process,
            patch.object(destripe_selfblur, "_custom_median_coadd") as coadd,
            redirect_stdout(self.log),
        ):
            coadd.side_effect = lambda files, out, *_: fits.PrimaryHDU().writeto(out)
            destripe_selfblur.run_selfblur_refine("T", {"filter": "F444W"})
        edited = [p for call in process.call_args_list for p in call.args[0].values()]
        self.assertEqual(names(edited), ["wide_tweakreg.fits"])
        self.assertEqual(names(coadd.call_args.args[0]), ["wide_tweakreg.fits"])

    def test_every_stacking_step_uses_the_same_exclusions(self):
        folder = self.root / "T" / "F200W" / "04_stage3"
        cal = self.root / "T" / "F200W" / "03_stage2"
        for name, target, dec in (("good", "N159", 1.0), ("south", "LHA-120-N-159S", 1.0),
                                  ("outside", "N159", 5.0), ("bad_nrcb1", "N159", 1.0)):
            primary = fits.PrimaryHDU()
            primary.header["FILTER"] = "F200W"
            primary.header["PUPIL"] = "CLEAR"
            primary.header["TARGPROP"] = target
            sci = fits.ImageHDU(name="SCI")
            sci.header["DEC_REF"] = dec
            for place, suffix in ((folder, "tweakreg"), (cal, "cal")):
                place.mkdir(parents=True, exist_ok=True)
                fits.HDUList([primary, sci]).writeto(place / f"{name}_{suffix}.fits")
        before = names(folder.iterdir())
        with (
            patch.object(mosaic, "ROOT_DIR", self.root),
            patch.object(mosaic, "TARGET_NAME_EXCLUDE_SUBSTRINGS", ["159S"]),
            patch.object(mosaic, "CROP_DEC_RANGE", (0.0, 2.0)),
            patch.object(mosaic, "EXCLUDE_FILE_PATTERNS", [("bad", "nrcb1")]),
            patch.object(mosaic, "_custom_median_coadd") as stage3,
            patch.object(destripe_selfblur, "ROOT_DIR", self.root),
            patch.object(destripe_selfblur, "_process_detector", return_value=True) as process,
            patch.object(destripe_selfblur, "_custom_median_coadd") as restack,
            redirect_stdout(self.log),
        ):
            mosaic.run_stage_3("T", {"filter": "F200W"})
            restack.side_effect = lambda files, out, *_: fits.PrimaryHDU().writeto(out)
            destripe_selfblur.run_selfblur_refine("T", {"filter": "F200W"})
        edited = [p for call in process.call_args_list for p in call.args[0].values()]
        self.assertEqual(names(stage3.call_args.args[0]), ["good_tweakreg.fits"])
        self.assertEqual(names(restack.call_args.args[0]), ["good_tweakreg.fits"])
        self.assertEqual(names(edited), ["good_tweakreg.fits"])
        self.assertEqual([n for n in names(folder.iterdir()) if "tweakreg" in n], before)


if __name__ == "__main__":
    unittest.main()
