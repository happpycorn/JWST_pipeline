"""Restack L483 F444W from its CLEAR exposures only, with the pipeline coadd.

    python -m scripts.l483_f444w COPY_OF_SLICES OUTPUT.fits

The saved F444W mosaic mixes in six F470N exposures: they share FILTER=F444W and
differ only in PUPIL. Give this a copy of the slices, since the coadd writes caches
beside them.
"""

import sys
from pathlib import Path

import config  # noqa: F401  sets the CRDS paths before jwst is imported
from astropy.io import fits

from core.mosaic import _custom_median_coadd

if __name__ == "__main__":
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    files = [str(p) for p in sorted(folder.glob("*_tweakreg.fits")) if fits.getheader(p)["PUPIL"] == "CLEAR"]
    if len(files) != 24:
        raise SystemExit(f"Expected 24 CLEAR slices, found {len(files)}")
    _custom_median_coadd(files, str(out), folder)
