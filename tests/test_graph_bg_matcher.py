import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from telescopes.jwst.graph_bg_matcher import (
    _input_signatures,
    _load_offsets_cache,
    _save_offsets_cache,
    _solution_diagnostics,
    _solve_global_offsets,
)


class BackgroundGraphTests(unittest.TestCase):
    def test_connected_graph_solves_relative_offsets(self):
        records = [(0, 1, 1.0), (1, 2, 2.0), (0, 2, 3.0)]

        offsets = _solve_global_offsets(3, records)

        np.testing.assert_allclose(offsets, [0.0, 1.0, 3.0], atol=1e-10)
        report = _solution_diagnostics(offsets, records, ["a", "b", "c"])
        self.assertLess(report["residual"]["abs_max"], 1e-10)
        self.assertEqual(report["degree_min"], 2)

    def test_disconnected_graph_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "不連通群組"):
            _solve_global_offsets(4, [(0, 1, 1.0), (2, 3, 1.0)])

    def test_nonfinite_edge_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "不是有限值"):
            _solve_global_offsets(2, [(0, 1, float("nan"))])

    def test_v2_cache_round_trip_and_v1_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "offsets.json"
            first = Path(tmp) / "a"
            second = Path(tmp) / "b"
            first.touch()
            second.touch()
            signatures = _input_signatures([first, second])
            diagnostics = {"residual": {"rms": 0.0}}
            _save_offsets_cache(
                path, signatures, ["a", "b"], np.array([0.0, 1.0]), diagnostics
            )

            loaded = _load_offsets_cache(path, signatures)
            self.assertEqual(loaded["schema_version"], 3)
            self.assertEqual(loaded["offsets"], {"a": 0.0, "b": 1.0})

            first.write_text("changed", encoding="utf-8")
            changed_signatures = _input_signatures([first, second])
            self.assertIsNone(_load_offsets_cache(path, changed_signatures))

            path.write_text(json.dumps({
                "files": ["a", "b"],
                "offsets": {"a": 0.0, "b": 1.0},
            }), encoding="utf-8")
            self.assertIsNone(_load_offsets_cache(path, signatures))


if __name__ == "__main__":
    unittest.main()
