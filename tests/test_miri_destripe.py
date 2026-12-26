import unittest
from pathlib import Path
from unittest.mock import patch

import config  # noqa: F401  Set up CRDS before importing JWST.
from telescopes.jwst import pipeline12


class MiriDestripeTests(unittest.TestCase):
    def test_unsplit_miri_rate_respects_switch(self):
        path = Path("mirimage_rate.fits")
        for enabled in (False, True):
            with (
                self.subTest(enabled=enabled),
                patch.object(pipeline12, "DESTRIPE_STAGE1_ENABLED", enabled),
                patch.object(pipeline12.datamodels, "open") as open_model,
                patch.object(pipeline12, "_destripe_single_amp_1f") as destripe,
            ):
                open_model.return_value.__enter__.return_value.meta.instrument.name = (
                    "MIRI"
                )
                self.assertEqual(pipeline12._split_rate_into_amps(path), [path])
                if enabled:
                    destripe.assert_called_once_with(path)
                else:
                    destripe.assert_not_called()
