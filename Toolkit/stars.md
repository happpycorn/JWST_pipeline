# Subtracting stars from a linear band

[Toolkit](README.md) · [Past subtraction trials](../Experience/Topics/stars.md) · [Restoration](restoration.md) · [Add display stars](color.md)

Use one filter at a time. Keep the original mosaic, observed coverage and signed residual. Separate the **measured model** used for subtraction from the **display layer** used at the end.

## Build a model or bring one

If you already have a model image in the same units and on the same grid, go directly to subtraction. Otherwise prepare a centered odd-sized 2D PSF sampled and oriented like this band. Remove its background pedestal. Prepare a CSV with these columns.

| Column | Meaning |
|---|---|
| `x` | Zero-based column in the FITS array |
| `y` | Zero-based row in the stored array, before a viewer flips it |
| `flux` | Positive sum of the modeled star's pixel values above local background in the band's working units |

Measure positions and fluxes per band. For a surface-brightness image, converting catalog flux in Jy to the required pixel sum involves the pixel solid angle and unit scale. The tool does no detection, photometric conversion or fitting. Set `BAND`, `PSF` and `CATALOG` to existing files.

```bash
jwst_env/bin/python -m Toolkit star-model "${BAND:?}" \
  --psf "${PSF:?}" --catalog "${CATALOG:?}" -o stars-linear.fits
```

[The renderer](stars.py) normalizes one supplied PSF to unit sum, shifts it with bilinear interpolation, sums overlaps and clips stamps at frame edges without rescaling. Include sources outside the crop whose wings enter it. Subpixel interpolation broadens a narrow PSF. Use a fitted external model for spatially varying or undersampled PSFs and for extended diffraction spikes.

## Subtract and inspect

```bash
jwst_env/bin/python -m Toolkit subtract-stars "${BAND:?}" stars-linear.fits -o residual.fits
```

Check a bright isolated star, a crowded region, a dark patch and long spikes with one stretch. The residual can go negative. Dipoles suggest an offset. A broad trough suggests over-subtraction or a pedestal. Verify that the residual plus the model recovers the band within float32 precision on valid pixels. Keep core repair and nonlinear removal as separate trials. [N159's later recipe](../Experience/Topics/stars.md) includes a wide-field PSF, StarNet and repairs requiring external data.

For a finished display, use [Screen](color.md) with **two stretched RGB layers**. The linear subtraction model is a different input.
