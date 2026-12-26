"""Unit tests for Toolkit.color.nb_blend and cross-platform config defaults."""

import importlib
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

import config
from Toolkit.color import nb_blend


class NbBlendTests(unittest.TestCase):
    def test_single_channel_subtracts_continuum_and_clamps_negative(self):
        broad = np.full((4, 4), 10.0, dtype=np.float32)
        broad[0, 0] = 20.0  # bright star continuum
        narrow = np.full((4, 4), 5.0, dtype=np.float32)
        narrow[0, 0] = 7.0  # continuum matches q=0.2 * 10 = 2
        narrow[2, 2] = 9.0  # pure emission +4 above sky
        out = nb_blend(broad, narrow, ratio=0.5, q=0.2, k=2.0)
        self.assertEqual(out.dtype, np.float32)
        self.assertAlmostEqual(float(out[0, 0]), 20.0, places=5)
        self.assertAlmostEqual(float(out[1, 1]), 10.0, places=5)
        self.assertAlmostEqual(float(out[2, 2]), 14.0, places=5)

    def test_rgb_channel_first_with_mask_and_nan(self):
        broad = np.full((3, 3, 3), 1.0, dtype=np.float32)
        narrow = np.full((3, 3), 2.0, dtype=np.float32)
        narrow[1, 1] = 5.0
        narrow[0, 2] = np.nan
        mask = np.ones((3, 3), dtype=np.uint8)
        mask[2, 0] = 0
        out = nb_blend(broad, narrow, ratio=(1.0, 0.0, 0.5), q=0.0, k=1.0, mask=mask)
        self.assertEqual(out.shape, (3, 3, 3))
        self.assertAlmostEqual(float(out[0, 1, 1]), 4.0, places=5)
        self.assertAlmostEqual(float(out[1, 1, 1]), 1.0, places=5)
        self.assertAlmostEqual(float(out[2, 1, 1]), 2.5, places=5)
        self.assertTrue(np.isnan(out[:, 0, 2]).all())
        self.assertTrue(np.isnan(out[:, 2, 0]).all())


class ConfigPlatformTests(unittest.TestCase):
    def test_env_override_and_platform_defaults(self):
        clean_env = {k: v for k, v in os.environ.items()
                     if k not in ('ASTRO_ROOT', 'PIPE_ROOT', 'ASTRO_ARCHIVE', 'STARNET_DIR', 'GRAXPERT')}
        try:
            with patch.dict(os.environ, clean_env, clear=True):
                with patch.object(sys, 'platform', 'darwin'):
                    mod = importlib.reload(config)
                    self.assertEqual(mod.ROOT_DIR, Path('/Users/corn/Documents/Siril'))
                    self.assertEqual(mod.ARCHIVE_DIR, Path("/Volumes/Corn's_Disk/Astrophotography"))
                with patch.object(sys, 'platform', 'linux'):
                    mod = importlib.reload(config)
                    self.assertEqual(mod.ROOT_DIR, Path('/mnt/c/Users/happp/Documents/Astronomy'))
                    self.assertEqual(mod.ARCHIVE_DIR, Path('/mnt/d/Astronomy'))
            with patch.dict(os.environ, {**clean_env, 'ASTRO_ROOT': '/tmp/custom-astro'}, clear=True):
                mod = importlib.reload(config)
                self.assertEqual(mod.ROOT_DIR, Path('/tmp/custom-astro'))
            both = {**clean_env, 'ASTRO_ROOT': '/tmp/custom-astro', 'PIPE_ROOT': '/tmp/custom-pipe'}
            with patch.dict(os.environ, both, clear=True):
                mod = importlib.reload(config)
                self.assertEqual(mod.ROOT_DIR, Path('/tmp/custom-pipe'))
        finally:
            importlib.reload(config)


if __name__ == '__main__':
    unittest.main()
