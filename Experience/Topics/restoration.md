# Choosing a deconvolution method

[Toolkit](../../Toolkit/README.md) · [Star removal](stars.md) · [Color and contrast](color.md) · [N159 processing record](../Projects/n159/processing.md)

Choose the input first. A single Stage 3 image with usable stars supports an empirical point spread function (PSF). For an already starless image, recover a PSF measured before subtraction on the same grid or model it and test against the original stars. Keep an untouched control for both.

## One band with stars

The standalone command `python -m telescopes.jwst deconv` uses tiled Richardson–Lucy. The main pipeline leaves restoration off by default. Set `IMAGE` to one linear 2D FITS with image data in HDU 0 or 1. From the repository root, compare two iteration counts with the same PSF.

```bash
trial=$(mktemp -d) || exit 1
printf 'Results in %s\n' "$trial"
jwst_env/bin/python -m telescopes.jwst deconv "${IMAGE:?Set IMAGE to a Stage 3 FITS}" \
  -n 5 -o "$trial/first" &&
jwst_env/bin/python -m telescopes.jwst deconv "$IMAGE" \
  --psf "$trial/first/psf_used.fits" -n 15 -o "$trial/second"
```

Run trials sequentially. [The implementation](../../telescopes/jwst/deconv.py) shares a scratch file named `deconv.dat` under `PCA_TMP_DIR`. Reusing an output directory overwrites `psf_used.fits`, `deconv_report.png` and matching `*_deconv.fits`. The standalone default is `07_Deconv/` beside the input. Keep the original masks and extensions separately. The code restores nonfinite pixels as NaN, but the output writes a single image HDU.

| Symptom | Check before increasing iterations |
| --- | --- |
| Dark squares the size of the kernel | Inspect the PSF pedestal. Local background subtraction plus outer-ring correction reduced the N159 outer-to-peak ratio from 0.00190 to 0.000316. The empirical path warns above 0.001. Revisit star selection, `--nsigma` and `--size`. |
| Rings, granular shadows or bright rims near gaps | Compare identical stretches of bright stars, faint sky, tile boundaries and coverage edges. Prefer fewer iterations if texture follows noise or masking. |
| Too few isolated stars | Use [stpsf_models.py](../../Toolkit/stpsf_models.py) `stamp` in `stpsf_env` with `STPSF_PATH`, the correct instrument and filter, and `--match "$IMAGE"`. Inspect the odd-sized kernel and its orientation before passing it via `--psf`. Matching WCS pixel scale alone cannot reproduce the mosaic's effective blur. |

The [Stage 7 log](../../NOTES.md) records F115W widths of 1.95 px for STPSF and 2.52 px for the empirical PSF. The narrower model yielded a smaller peak gain in this test (2.37× vs 2.81×). Use measured controls when choosing between them.

## Starless bands on the final grid

N159 tested **alternative** branches. Version 51B was the control. Version 52B restored the combined luminance. Version 53 restored each starless band **before** fitting the six components. Applying both would sharpen twice.

For just the core 53A/B operation, [run the standalone command](../../Toolkit/restoration.md#restore-a-starless-band) on a linear band with its measured PSF.

Under the external `Proposal 5114/53_N159_BandPSF/` directory, inspect these files first.

| Files | Decision |
| --- | --- |
| `PSF53.fits`, `calibration.csv` | Match planes by `BAND1` through `BAND9`. Widths were calibrated on pre-removal stars with 605 of 2,954 band measurements held out. |
| `recipe/transfer.py`, `transfer.csv` | 53A limits gain independently per filter. 53B aims for a common response and can soften sharper bands. Both use a 53 × 53 zero-sum correction derived from 37 × 37 PSF cores. |
| `recipe/band_restore.py` | Estimate noise from faint tiles, limit the local correction, suppress it near gaps and verify finite coverage. |
| `Compare.html`, `regions.csv` | Compare 52B and 53C at the same color, or 53B and 53C at the same luminance. Fine contrast also responds to noise and subtraction artifacts. |

The external `recipe/run.sh` takes a new work directory and defaults to saved `bands/` and PSFs. Check `recipe/reference.sh` and the [dependency table](../Projects/n159/processing.md) for the additional 06, 43, 48, 51B and 52 files. Its optional `raw` mode repeats projection and star removal from Stage 3 with additional local dependencies. The Git Richardson–Lucy command implements a different algorithm.
