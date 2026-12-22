import unittest

import config


class ConfigDefaultsTests(unittest.TestCase):
    def test_deconvolution_is_opt_in(self):
        self.assertFalse(config.DECONV_ENABLED)


if __name__ == "__main__":
    unittest.main()
