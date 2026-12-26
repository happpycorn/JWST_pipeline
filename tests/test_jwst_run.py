import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from telescopes.jwst import run as main


class MainSafetyTests(unittest.TestCase):
    def test_existing_stage3_skips_every_mutating_stage_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = root / "Target" / "F100" / "04_stage3"
            stage.mkdir(parents=True)
            (stage / "Target_F100_final_i2d.fits").touch()
            tasks = root / "tasks.json"
            tasks.write_text(
                json.dumps(
                    {
                        "target": "Target",
                        "tasks": [
                            {
                                "proposal_id": "1",
                                "instrument": "NIRCAM/IMAGE",
                                "filter": "F100",
                                "enabled": True,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            with (
                patch.object(main.config, "ROOT_DIR", root),
                patch.object(main, "download_uncal_data") as download,
                patch.object(main, "run_stages_1_and_2") as stage12,
                patch.object(main, "run_stage_3") as stage3,
                patch.object(main, "run_selfblur_refine") as selfblur,
                patch.object(main, "deconvolve_band") as deconvolve,
                patch.object(main, "cleanup_band") as cleanup,
            ):
                result = main.run_main(tasks_path=tasks)

            self.assertEqual(result, 0)
            for mocked in (download, stage12, stage3, selfblur, deconvolve, cleanup):
                mocked.assert_not_called()
            manifests = list((root / "Target" / "_run_manifests").glob("run_*.json"))
            self.assertEqual(len(manifests), 1)
            saved = json.loads(manifests[0].read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "complete")
            self.assertEqual(saved["band_status"]["F100"]["status"], "skipped_existing")
            self.assertEqual(saved["selection"]["exclude_targets"], ["OFF-FIELD"])

    def run_two_bands(self, root, stage3, **options):
        tasks = root / "tasks.json"
        row = {"proposal_id": "1", "instrument": "NIRCAM/IMAGE", "enabled": True}
        rows = [{**row, "filter": band} for band in ("F100", "F200")]
        tasks.write_text(json.dumps({"target": "Proposal 5114", "tasks": rows}))
        with (
            patch.object(main.config, "ROOT_DIR", root),
            patch.object(main, "download_uncal_data", return_value=["x"]) as download,
            patch.object(main, "run_stages_1_and_2", return_value=(1, 0)),
            patch.object(main, "run_stage_3", side_effect=stage3) as run_stage_3,
            patch.object(main, "run_selfblur_refine") as selfblur,
            patch.object(main, "cleanup_band"),
            patch.object(main, "RETRY_WAIT_SEC", 0),
        ):
            code = main.run_main(tasks_path=tasks, **options)
        saved = next((root / "Proposal 5114" / "_run_manifests").glob("run_*.json"))
        rules = [call.args[-1] for m in (download, run_stage_3, selfblur) for call in m.mock_calls]
        return code, json.loads(saved.read_text())["band_status"], rules

    def test_target_rules_reach_every_stage_and_a_failed_band_does_not_stop_the_next(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, tries = Path(tmp), []

            def stage3(target, task, rules):
                tries.append(task["filter"])
                if task["filter"] == "F100":
                    raise OSError("catalog")
                folder = root / target / task["filter"] / "04_stage3"
                folder.mkdir(parents=True)
                (folder / "final_i2d.fits").touch()

            code, status, rules = self.run_two_bands(root, stage3, attempts=2)
        self.assertEqual(code, 1)
        self.assertEqual(tries, ["F100", "F100", "F200"])
        self.assertEqual([s["status"] for s in status.values()], ["failed", "complete"])
        self.assertEqual({r.exclude_targets for r in rules}, {("OFF-FIELD", "159S")})

    def test_one_attempt_stops_at_the_first_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(OSError):
                self.run_two_bands(Path(tmp), OSError("catalog"))


if __name__ == "__main__":
    unittest.main()
