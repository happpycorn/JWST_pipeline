# RGB, independent luminance and final Screen blend

[Toolkit](README.md) · [Layer conventions](README.md#fits-layer-conventions) · [Spectral separation](separation.md) · [Color trials](../Experience/Topics/color.md)

Each command is independent. Use the same orientation, grid and valid footprint throughout. [The color functions](color.py) operate in the supplied pixel encoding. They perform no color-profile conversion.

## 1. Assemble RGB

Pass monochrome planes in actual red, green, blue order. Here the L483 continuum fit supplies them. Set `D` to the external L483 directory.

```bash
jwst_env/bin/python -m Toolkit rgb "${D:?}/06_NMF/continuum_red.fits" \
  "$D/06_NMF/continuum_mid.fits" "$D/06_NMF/continuum_blue.fits" -o linear-rgb.fits
```

The command only stacks the planes. Signed intensities and relative scaling survive. To change the palette, change the inputs or compute new channel mixtures first. [N159's processing record](../Experience/Projects/n159/processing.md) gives one explicit mixture. Inspect the histogram and stretch a copy for display before using either command below.

## 2. Change detail while keeping color

```bash
jwst_env/bin/python -m Toolkit recolor detail-y.fits stretched-rgb.fits -o nebula.fits
```

Both inputs must be in [0, 1]. Supply a single-channel, stretched luminance map and a three-channel color reference. The command adapts N159 53D's RGB/Y transfer with Y = 0.39 R + 0.43 G + 0.18 B. Near black (Y ≤ 1e−7) it uses neutral gray. It reduces saturation where necessary to preserve the requested luminance inside the gamut. Compare gray structure and color boundaries separately at 100% and at thumbnail size.

## 3. Add the stars once

```bash
jwst_env/bin/python -m Toolkit screen nebula.fits display-stars.fits -o final-rgb.fits
```

Both inputs must be stretched RGB in [0, 1]. Screen computes `nebula + (1 − nebula) × stars`. Black stars leave the background intact. Check highlights, crowded wings and the originally starless layer for old halos. Export the resulting display FITS in your editor with the intended orientation and profile. For a verified N159 RGB16 TIFF and JPEG replay use [the dedicated renderer](../Experience/Projects/n159/README.md).

## Finished pictures

| Picture | Command | Record |
|---|---|---|
| N159 version 55 | `python -m targets n159 picture` | [Guide](../Experience/Projects/n159/README.md) |
| L483 version 11 | `python -m targets l483 nebula`, then `picture` | [Record](../Experience/Projects/l483/README.md#commands) |
| IC 2163 version 20 | `python -m targets ic2163 picture` | [Record](../Experience/Projects/ic2163-ngc2207/README.md) |

Tone settings of N159 and L483 are in [tone.py](tone.py), those of IC 2163 in [luminance.py](luminance.py). The two chains differ on purpose. The first restores contrast in clouds of a nebula, the second keeps measured faint light and grain of a galaxy.

## IC 2163 wallpaper

The numbered folders `13_full_chain` onward in the target folder are finished wallpapers, and the highest number is the newest. This rebuilds version 20 from the saved starless bands and components in about a minute and writes to `~/scratch/ic2163/picture`.

```bash
jwst_env/bin/python -m targets ic2163 picture
jwst_env/bin/python -m targets ic2163 picture --dim 1.15 --work "$HOME/scratch/ic2163-darker"
```

`--keep` returns the grain that denoising removed and `--soft` lowers grain in dark areas with a plain Gaussian. `--fade` and `--wisp` control the outer starlight and faint dust. `--dim` darkens the whole picture. The defaults are version 20.

The palettes 06 to 12 that came before the wallpaper are kept as pictures. Their scripts are at tag `before-unify`.
