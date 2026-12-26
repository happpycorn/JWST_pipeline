import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.io import fits
from astropy.table import Table

import config
from telescopes.jwst import __main__ as commands
from telescopes.jwst import scout


class CommandTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_scout_groups_images_and_skips_other_modes(self):
        rows = Table(
            {
                "proposal_id": ["1", "1", "1"],
                "instrument_name": ["NIRCAM/IMAGE", "NIRCAM/IMAGE", "NIRSPEC/IFU"],
                "filters": ["F200W", "F200W", "F100LP"],
                "t_exptime": [10.0, 20.04, 5.0],
            }
        )
        out = self.root / "tasks.json"
        with patch.object(scout.Observations, "query_criteria", return_value=rows) as query:
            self.assertEqual(commands.main(["scout", "--proposal", "1", "-o", str(out)]), 0)
        self.assertEqual(query.call_args.kwargs, {"obs_collection": "JWST", "proposal_id": "1"})
        saved = json.loads(out.read_text())
        self.assertEqual((saved["target"], saved["ra"]), ("Proposal 1", None))
        self.assertEqual(len(saved["tasks"]), 1)
        self.assertEqual(saved["tasks"][0]["num_exposures"], 2)
        self.assertEqual(saved["tasks"][0]["total_exptime_sec"], 30.0)

    def test_align_needs_one_product_per_band(self):
        folder = self.root / "T" / "F200W" / "04_stage3"
        folder.mkdir(parents=True)
        (folder / "T_final_i2d.fits").touch()
        with (
            patch.object(config, "ROOT_DIR", self.root),
            patch("telescopes.jwst.alignment.run_alignment") as run,
        ):
            commands.main(["align", "T", "--bands", "F200W", "-o", "new"])
            self.assertEqual(run.call_args.kwargs["output_dir"], self.root / "T" / "new")
            with self.assertRaises(SystemExit):
                commands.main(["align", "T", "--bands", "F200W", "F444W"])
            self.assertEqual(run.call_count, 1)

    def test_nmf_reads_a_recipe_and_projects_on_its_own_basis(self):
        folder = self.root / "T" / "layers"
        folder.mkdir(parents=True)
        rng = np.random.default_rng(0)
        smooth, line = rng.uniform(1, 2, (2, 60, 60))
        for band, data in (
            ("F187N", smooth + line),
            ("F200W", smooth + 0.1 * line),
            ("F444W", 0.5 * smooth),
        ):
            fits.writeto(folder / f"aligned_{band}.fits", data.astype("f4"))
        recipe = self.root / "recipe.json"
        recipe.write_text(
            json.dumps(
                [
                    {"name": "line", "kind": "ratio", "num": "F187N", "den": "F200W", "alpha": 0},
                    {"name": "continuum", "kind": "flat", "alpha": 1.0},
                ]
            )
        )
        common = ["nmf", "T", "-i", "layers", "-n", "2000", "--exclude", "MIRI"]
        with (
            patch("telescopes.jwst.nmf.ROOT_DIR", self.root),
            patch("telescopes.jwst.nmf.NMF_TMP_DIR", self.root / "tmp"),
        ):
            with self.assertRaises(ValueError):
                commands.main([*common, "-o", "none"])
            commands.main([*common, "--recipe", str(recipe), "-o", "first"])
            commands.main([*common, "--project-with", "first", "-o", "second"])
        for name in ("line", "continuum"):
            first, second = (
                fits.getdata(self.root / "T" / run / f"nmf_{name}.fits")
                for run in ("first", "second")
            )
            self.assertTrue(np.isfinite(first).all())
            np.testing.assert_array_equal(first, second)


if __name__ == "__main__":
    unittest.main()
