import tempfile
import unittest
from pathlib import Path

from astropy.io import fits

import config  # noqa: F401  Set up CRDS before importing core modules.
from core.selection import Selection, drop_crop_and_bad, for_target


class SelectionTests(unittest.TestCase):
    def test_target_rules_come_from_the_target_module(self):
        self.assertEqual(for_target("Proposal 5114").exclude_targets, ("OFF-FIELD", "159S"))
        for name in ("L483", "NGC 5134", "SN 2025wny", "never seen"):
            self.assertEqual(for_target(name), Selection())

    def test_names_ignore_case(self):
        rules = Selection(("OFF-FIELD", "159S"))
        self.assertTrue(rules.drops_target("n159-off-field"))
        self.assertTrue(rules.drops_target("LHA-120-N-159s"))
        self.assertFalse(rules.drops_target("LHA-120-N-159"))

    def test_pointing_falls_back_to_crval_and_unreadable_files_are_dropped(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = []
            for name, cards in (
                ("ref", {"DEC_REF": 1.0, "CRVAL2": 9.0}),
                ("crval", {"CRVAL2": 1.0}),
                ("none", {}),
            ):
                sci = fits.ImageHDU(name="SCI")
                sci.header.update(cards)
                files.append(str(Path(tmp) / f"{name}.fits"))
                fits.HDUList([fits.PrimaryHDU(), sci]).writeto(files[-1])
            files.append(str(Path(tmp) / "missing.fits"))
            kept = drop_crop_and_bad(files, Selection(dec_range=(0.0, 2.0)))
            self.assertEqual(kept, files[:2])
            self.assertEqual(drop_crop_and_bad(files, Selection()), files)


if __name__ == "__main__":
    unittest.main()
