import unittest

from telescopes.jwst import settings


class ConfigDefaultsTests(unittest.TestCase):
    def test_deconvolution_is_opt_in(self):
        self.assertFalse(settings.DECONV_ENABLED)


if __name__ == "__main__":
    unittest.main()
