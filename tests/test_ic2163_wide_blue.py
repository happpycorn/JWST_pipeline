import unittest

import numpy as np

from scripts.ic2163_wide_blue import join


class TestJoin(unittest.TestCase):
    def test_each_side_keeps_its_own_area(self):
        inner = np.full((200, 300), 2.0, "f4")
        inner[:, 180:] = np.nan
        outer = np.full((200, 300), 1.0, "f4")
        outer[:20, 200:] = np.nan
        out, share = join(inner, outer)
        self.assertTrue(np.allclose(out[:, :100], 2))  # Frame edge is no seam.
        self.assertTrue(np.allclose(out[50:, 200:], 1))
        self.assertTrue(np.isnan(out[:20, 200:]).all())
        self.assertTrue((np.abs(np.diff(out[100, :])) < 0.05).all())
        self.assertEqual(share[100, 250], 0)


if __name__ == "__main__":
    unittest.main()
