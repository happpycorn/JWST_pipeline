"""Output grids. Every exposure is resampled once, straight onto its final grid."""

from dataclasses import dataclass, replace

import numpy as np
from astropy.wcs import WCS


def mapped(w, matrix):
    """The grid `w` seen through an affine map of its zero-based pixels."""
    a = matrix[:, :2]
    w.wcs.crpix = a @ (w.wcs.crpix - 1) + matrix[:, 2] + 1
    w.wcs.cd = w.wcs.cd @ np.linalg.inv(a)
    w.wcs.set()
    return w


def compose(outer, inner):
    a = outer[:, :2]
    return np.column_stack([a @ inner[:, :2], a @ inner[:, 2] + outer[:, 2]])


@dataclass(frozen=True)
class Grid:
    """TAN grid with north turned by `angle` degrees. `turn` maps it to a second frame."""

    crval: tuple
    angle: float
    scale: float  # arcsec
    crpix: tuple
    shape: tuple  # rows, columns
    turn: np.ndarray | None = None
    first: tuple | None = None  # Shape before `turn`.

    def base(self):
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.wcs.crval = list(self.crval)
        t = np.radians(self.angle)
        c, s = np.cos(t), np.sin(t)
        w.wcs.cd = self.scale / 3600 * np.array([[-c, s], [s, c]])
        w.wcs.crpix = list(self.crpix)
        w.pixel_shape = (self.first or self.shape)[::-1]
        w.pscale = self.scale
        return w

    def wcs(self):
        w = self.base()
        if self.turn is not None:
            w = mapped(w, self.turn)
            w.pixel_shape = self.shape[::-1]
        return w

    def registered(self, matrix):
        """Grid for an exposure whose catalog needs `matrix` to reach the reference."""
        matrix = np.asarray(matrix)
        if self.turn is not None:
            matrix = compose(self.turn, matrix)
        return mapped(self.base(), matrix)

    def turned(self, shape, tilt, center):
        """Frame of another shape, turned by `tilt` degrees counterclockwise on a screen
        with y down, with `center` (zero-based x, y of this grid) in its middle."""
        t = np.radians(tilt)
        a = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
        middle = (np.array(shape[::-1]) - 1) / 2
        turn = np.column_stack([a, middle - a @ np.array(center)])
        return replace(self, shape=shape, turn=turn, first=self.shape)
