import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import main


class MainSafetyTests(unittest.TestCase):
    def test_existing_stage3_skips_every_mutating_stage_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = root / "Target" / "F100" / "04_stage3"
            stage.mkdir(parents=True)
            (stage / "Target_F100_final_i2d.fits").touch()
            tasks = root / "tasks.json"
            tasks.write_text(json.dumps({
                "target": "Target",
                "tasks": [{
                    "proposal_id": "1",
                    "instrument": "NIRCAM/IMAGE",
                    "filter": "F100",
                    "enabled": True,
                }],
            }), encoding="utf-8")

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


if __name__ == "__main__":
    unittest.main()
