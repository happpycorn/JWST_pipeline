import unittest

from scripts.correct_n159_f212n_roi import _select_model


def _report(constant_median, plane_median, constant_p90=1.0, plane_p90=1.0):
    return {"heldout_constant": {"median_abs": constant_median,
                                  "p90_abs": constant_p90},
            "heldout_plane": {"median_abs": plane_median,
                               "p90_abs": plane_p90}}


class F212NCorrectionTests(unittest.TestCase):
    def test_plane_needs_material_heldout_improvement(self):
        self.assertEqual(_select_model(_report(0.20, 0.12)), "plane")
        self.assertEqual(_select_model(_report(0.20, 0.19)), "constant")

    def test_plane_rejected_when_error_tail_worsens(self):
        self.assertEqual(_select_model(_report(0.20, 0.12, 1.0, 1.1)), "constant")

    def test_zero_error_does_not_select_plane(self):
        self.assertEqual(_select_model(_report(0.0, 0.0)), "constant")


if __name__ == "__main__":
    unittest.main()
