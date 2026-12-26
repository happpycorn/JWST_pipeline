"""STPSF models for L483, following N159 trials 39 (inner stamp) and 40 (exit pupil).

Run in stpsf_env, with STPSF_PATH set and the wavefront file already in its OPD folder:

    python scripts/l483_psf.py WAVEFRONT.fits OUTPUT_DIR F335M F444W ...

Writes <band>_psf.fits (2x oversampled, 14 arcsec wide) and <band>.npz with the exit
pupil that l483_wide.py propagates to 60 arcsec.
"""

import sys
from pathlib import Path

import numpy as np
import stpsf


def main(opd, dest, bands):
    dest.mkdir(parents=True, exist_ok=True)
    start = stpsf.NIRCam()
    start.load_wss_opd(opd, plot=False)
    for b in bands:
        short = int(b[1:4]) < 240
        cam = stpsf.NIRCam()
        if b == "F470N":
            cam.detector = "NRCB5"
        cam.filter = b
        cam.detector = "NRCB1" if short else "NRCB5"
        cam.pupilopd = start.pupilopd
        psf = cam.calc_psf(fov_pixels=451 if short else 223, oversample=2, nlambda=7, normalize="last", add_distortion=False)
        psf.writeto(dest / f"{b}_psf.fits", overwrite=True)
        wave = psf[0].header["WAVELEN"]
        _, planes = cam.calc_psf(fov_pixels=23, oversample=2, monochromatic=wave, normalize="last",
                                 add_distortion=False, return_intermediates=True)
        f = planes[-2]
        np.savez(dest / f"{b}.npz", amp=f.amplitude.astype("f4"), opd=np.float32(f.phase * wave / (2 * np.pi)))
        print(b, cam.detector, wave, psf[0].data.shape, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), sys.argv[3:])
