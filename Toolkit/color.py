"""Display operations. RGB arrays are channel first, in FITS storage order."""

import numpy as np


def luminance(rgb):
    # Preserve the N159 display recipe's definition of Y.
    return 0.39 * rgb[0] + 0.43 * rgb[1] + 0.18 * rgb[2]


def recolor(y, rgb):
    """Borrow chromaticity, reducing saturation uniformly at the gamut boundary."""
    source = luminance(rgb)
    ratio = np.ones_like(rgb)
    np.divide(rgb, source, out=ratio, where=source > 1e-7)
    direction = ratio - 1
    strength = np.minimum(y, (1 - y) / np.maximum(direction.max(axis=0), 1e-7))
    return np.clip(y + strength * direction, 0, 1)


def screen(nebula, stars):
    return nebula + (1 - nebula) * stars
