# Deconvolution

[Toolkit](README.md) · [Compare the algorithms](../Experience/Topics/restoration.md) · [Stars](stars.md)

The default driver leaves deconvolution off. [run_deconv.py](../scripts/run_deconv.py) accepts one 2D FITS with pixels in HDU 0 or 1. For a mosaic with isolated stars, start on its native grid before cross-filter resampling. Set `IMAGE` to the input and use new output directories.

```bash
jwst_env/bin/python scripts/run_deconv.py "${IMAGE:?}" -n 5 --size 31 -o rl-05 &&
jwst_env/bin/python scripts/run_deconv.py "$IMAGE" -n 15 --psf rl-05/psf_used.fits -o rl-15
```

- **Measure.** Inspect `psf_used.fits` and `deconv_report.png`. Adjust `--fwhm` and `--nsigma` for detection. A pedestal or off-center core can create false structure.
- **Compare.** Inspect each `*_deconv.fits` against the untouched input at a fixed stretch. Check star peaks, ringing, faint clouds, noise, edge artifacts and tile boundaries. Keep the lowest iteration count that resolves the desired structure.
- **Save.** Record the exact input, model and parameters. [The RL implementation](../core/deconv.py) writes a single image HDU. Preserve coverage separately. Its default destination is `07_Deconv/` beside the input and matching filenames are overwritten. Run sequentially because the scratch filename is shared. [Cross-band alignment](alignment.md) still reads the original Stage 3 path.

## When stars are absent

Use an empirical PSF measured on a matching pre-subtraction frame, or generate a candidate with [make_psf.py](../tools/make_psf.py) in the STPSF environment. Set `STPSF_PATH` to the installed reference directory. This example assumes NIRCam F115W.

```bash
stpsf_env/bin/python tools/make_psf.py --instrument NIRCam --filter F115W \
  --match "${IMAGE:?}" --output f115w-psf.fits
```

Check pixel scale, rotation and effective width against real stars before using `--psf`. The [N159 53A/B approach](../Experience/Topics/restoration.md#starless-bands-on-the-final-grid) instead uses regularized corrections on individual starless bands. Its kernel calibration and saved layers are external. Choose one branch per trial to avoid sharpening twice.
