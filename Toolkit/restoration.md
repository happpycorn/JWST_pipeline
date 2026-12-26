# Deconvolution

[Toolkit](README.md) · [Compare the algorithms](../Experience/Topics/restoration.md) · [Stars](stars.md)

For linear, starless bands with calibrated PSFs, go to [53A/B](#restore-a-starless-band).

## Richardson–Lucy on a mosaic

The default driver leaves deconvolution off. `python -m telescopes.jwst deconv` accepts one 2D FITS with pixels in HDU 0 or 1. For a mosaic with isolated stars, start on its native grid before cross-filter resampling. Set `IMAGE` to the input and use new output directories.

```bash
jwst_env/bin/python -m telescopes.jwst deconv "${IMAGE:?}" -n 5 --size 31 -o rl-05 &&
jwst_env/bin/python -m telescopes.jwst deconv "$IMAGE" -n 15 --psf rl-05/psf_used.fits -o rl-15
```

- **Measure.** Inspect `psf_used.fits` and `deconv_report.png`. Adjust `--fwhm` and `--nsigma` for detection. A pedestal or off-center core can create false structure.
- **Compare.** Inspect each `*_deconv.fits` against the untouched input at a fixed stretch. Check star peaks, ringing, faint clouds, noise, edge artifacts and tile boundaries. Keep the lowest iteration count that resolves the desired structure.
- **Save.** Record the exact input, model and parameters. [The RL implementation](../telescopes/jwst/deconv.py) writes a single image HDU. Preserve coverage separately. Its default destination is `07_Deconv/` beside the input and matching filenames are overwritten. Run sequentially because the scratch filename is shared. [Cross-band alignment](alignment.md) still reads the original Stage 3 path.

## When stars are absent

Use an empirical PSF measured on a matching pre-subtraction frame, or generate a candidate with [stpsf_models.py](stpsf_models.py) in the STPSF environment. Set `STPSF_PATH` to the installed reference directory (`STPSF_DATA` in [config.py](../config.py)). This example assumes NIRCam F115W.

```bash
stpsf_env/bin/python Toolkit/stpsf_models.py stamp --instrument NIRCam --filter F115W \
  --match "${IMAGE:?}" --output f115w-psf.fits
```

Check pixel scale, rotation and effective width against real stars before using `--psf`. The [N159 53A/B approach](../Experience/Topics/restoration.md#starless-bands-on-the-final-grid) instead uses regularized corrections on individual starless bands. Its kernel calibration and saved layers are external. Choose one branch per trial to avoid sharpening twice.

## Restore a starless band

The [standalone 53A/B implementation](restoration.py) runs after star subtraction and before spectral fitting. It requires OpenCV. Use a linear, positive-background working image, preserving signed pixels and original coverage. Start both trials with the same input.

- **A** limits gain using that filter's measured width. Try this to retain fine detail.
- **B** aims for a shared response in output pixels. It can soften short-wavelength bands. The historical goal has a nominal FWHM of about 4.88 pixels. Local gain limits and the individual PSFs prevent an exact match.

For the archived N159 data, set `D` to the external `Proposal 5114/53_N159_BandPSF` directory. These commands write independent working layers to the current directory.

```bash
for mode in A B; do
  jwst_env/bin/python -m Toolkit restore "${D:?}/bands/F212N.fits" \
    --psf "$D/PSF53.fits" --band F212N --mode "$mode" -o "F212N-53$mode.fits" || break
done
```

For another field use a **new** PSF on that image's grid. If it is a single 2D FITS omit `--band`. The command also reads a stack labeled with `BAND1`, `BAND2`, etc. Supply an odd, centered, centrosymmetric PSF core, preferably 37 × 37. A checks the central profile out to eight pixels. A supplied `PSFPIXSC` or `PIXSCALE` in arcseconds must agree with the celestial grid to within 1%. Check scale yourself if either side lacks metadata. The N159 tuning is a starting point for display trials on another field.

The command estimates noise from faint, fully covered 128 × 128 tiles. It requires at least ten usable tiles. For a crop, pass `--noise` and `--mid` together from a representative run on the **same layer and scale**. They are stored in `R53NOISE` and `R53MID`. Keep the original footprint. A 53 × 53 correction is suppressed across gaps. Inspect correction images, rings, seams and dark regions before combining bands. The result is a float32 working layer for display.

### Replay check

With the archived `PSF53.fits`, all 18 float32 correction kernels (nine filters, two modes) matched the external `recipe/transfer.py` exactly. For F212N, both full-frame outputs matched `recipe/band_restore.py` over 10,400 × 11,616 pixels including the finite mask. The sampled noise and median were 2.36707258 and 20.02611446 in that image's working units. This checks restoration up to the handoff to spectral fitting. PSF calibration, residual repair, component fitting and tone mapping have their own dependencies.

## Other restorations in the Toolkit

| Case | Module | Used by |
|---|---|---|
| Few usable stars per band. Keep only the correction that other bands confirm | `trusted` in [restoration.py](restoration.py) | L483 |
| Damped steps with a field PSF for MIRI | [deconvolve.py](deconvolve.py) | IC 2163 `sharp` |
| Several cameras in one mosaic. Bring all of them to one star profile, then denoise | [matched.py](matched.py) | IC 2163 `restored` |
