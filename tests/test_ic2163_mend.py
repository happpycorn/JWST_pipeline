import unittest

import numpy as np

from scripts.ic2163_mend import mend


class MendTest(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:80, :80]
        self.r = np.hypot(x - 40, y - 40)
        self.truth = (5 + 200 * np.exp(-((self.r / 5) ** 2))).astype("f4")
        self.marker = (self.r < 4).astype("uint8")
        self.a = self.truth + 1
        self.a[(self.r >= 4) & (self.r < 6)] *= 0.6

    def test_dimmed_rim_is_restored(self):
        out, changed = mend(self.a, self.marker, self.truth)
        np.testing.assert_allclose(out[self.r < 6], self.truth[self.r < 6] + 1, rtol=0.06)
        np.testing.assert_array_equal(out[~changed], self.a[~changed])
        self.assertFalse(changed[self.r > 15.5].any())

    def test_estimated_core_is_left_alone(self):
        self.marker[40, 40] = 2
        out, changed = mend(self.a, self.marker, self.truth)
        self.assertFalse(changed.any())
        np.testing.assert_array_equal(out, self.a)


if __name__ == "__main__":
    unittest.main()
