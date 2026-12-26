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

## IC 2163 seven-band palettes

The [project record](../Experience/Projects/ic2163-ngc2207/README.md) lists the V9 optical and V4 infrared inputs. Work in a fresh directory with the WSL font and source trees from [the first replay](separation.md). The V4 switch verifies the signed primary data and footprints, estimates the blur from the new PSFs and bypasses the old visit offsets. Run from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
root='/mnt/c/Users/happp/Documents/JWST/IC 2163 + NGC 2207'
work=$(mktemp -d "$HOME/ic2163-colors.XXXXXXXX")
py=jwst_env/bin/python
"$py" -m scripts.ic2163_grid "$root" "$work/grid" --flat-v4
"$py" -m scripts.ic2163_unmix "$work/grid"
"$py" -m scripts.ic2163_repair "$work/grid" "$work/display"
"$py" -m scripts.ic2163_palette --hr "$work/grid" "$work/display" "$work/hr"
"$py" -m scripts.ic2163_palette "$work/grid" "$work/display" "$work/multicolor"
```

Open `mix.html` locally to switch palettes and export a JSON recipe. The 1680 × 740 browser preview uses 8-bit color coordinates and reduced luminance. The Python replay uses saved float maps and 5040 × 2220 display luminance. To render a saved recipe, set `recipe` to its path and use a fresh TIFF filename.

```bash
folder='/mnt/c/Users/happp/Documents/JWST/IC 2163 + NGC 2207/09_color_hr_v4_02'
jwst_env/bin/python -m scripts.ic2163_palette replay "$folder" "${recipe:?}" "$HOME/ic2163-custom.tif"
```

Keep `color_maps.fits` and `luminance.fits` together. Their masks identify original analysis support and display interpolation at their respective samplings. They cannot identify all neighboring pixels affected by smoothing. The RGB16 channel values are display encoded without an embedded ICC profile. For measurements use the original signed bands.

## IC 2163 A and F color controls

Start from the saved HR trial, including its SHA256SUMS. These display trials reuse the registered color maps, original HR TIFFs and luminance without rerunning calibration or fitting. Use fresh output directories.

```bash
src='/mnt/c/Users/happp/Documents/JWST/IC 2163 + NGC 2207/09_color_hr_v4_02'
work=$(mktemp -d "$HOME/ic2163-depth.XXXXXXXX")
jwst_env/bin/python -m scripts.ic2163_depth "$src" "$work/A"
jwst_env/bin/python -m scripts.ic2163_depth --f "$src" "$work/F"
```

Compare the rows of `structure.png` at the same zoom. F1 and F2 hold the original F linear-light Y fixed assuming sRGB. AF uses the same smoothed colors as F2 with enhanced A luminance. The post-render diagnostic in `orange_check.png` highlights the orange selection and dilates repaired pixels for visibility. The measurements in `results.json` use the undilated mask. These are relative display comparisons. Use the original science layers and masks for photometry.

## IC 2163 junction color trial

Supply the parent of 08_color_v4_01, 09_color_hr_v4_02 and 10_color_hr_v4_03. The script verifies each input against its archive manifest and creates a new output directory.

```bash
root='/mnt/c/Users/happp/Documents/JWST/IC 2163 + NGC 2207'
work=$(mktemp -d "$HOME/ic2163-junction.XXXXXXXX")
jwst_env/bin/python -m scripts.ic2163_junction "$root" "$work/trial"
(cd "$work/trial" && sha256sum -c SHA256SUMS)
```

Use AF_compare.png and F2_compare.png to compare identical crops under the same stretch. In bands.png each signed input has its own asinh display range for locating structures. Do not compare intensities across these panels. junction.fits records the spatial feather, support, repair mask, relative IR contrast and color coordinates before native-resolution blending. results.json records the two analysis-grid samples and the maximum sRGB linear-light Y error after TIFF readback.

## IC 2163 color that follows infrared brightness

This replaces the local feather with one formula for the whole frame. Warmth follows the mean MIRI brightness and the saved AF luminance stays fixed. Supply the same parent directory and a new output path.

```bash
root='/mnt/c/Users/happp/Documents/JWST/IC 2163 + NGC 2207'
work=$(mktemp -d "$HOME/ic2163-follow.XXXXXXXX")
jwst_env/bin/python -m scripts.ic2163_follow "$root" "$work/trial"
(cd "$work/trial" && sha256sum -c SHA256SUMS)
```

Compare `junction.png` with its MIRI panel to see which ridge each color belongs to. Adjust `bright` in `SETTINGS` for depth of orange and `pale` for how far knots with a high F1500W/F770W ratio return to pale gold. `follow.fits` holds the brightness and color coordinates. The colors are a display mapping, not a temperature.

## IC 2163 wallpaper

The numbered folders `13_full_chain` onward in the target folder are finished wallpapers, and the highest number is the newest. Each has its own README with the exact command. This one rebuilds version 20 from the saved starless bands and components in about two minutes.

```bash
root='/mnt/c/Users/happp/Documents/JWST/IC 2163 + NGC 2207'
in="$root/Work/v13_inputs"
jwst_env/bin/python -m scripts.ic2163_full render "$in/bands" "$in/components" "$in/layer_means.npz" "$HOME/ic2163-wallpaper" --width-hst 0.188 --toe 0 --keep 0.35 --floor 0.04 --wisp 3 --fade 1.5 --hush 0.6 --soft 0.45 --dim 1.08
```

`--keep` returns the grain that denoising removed and `--soft` lowers grain in dark areas with a plain Gaussian. `--fade` and `--wisp` control the outer starlight and faint dust. `--dim` darkens the whole picture.

## L483 in the N159 order

The [L483 record](../Experience/Projects/l483/README.md#commands) lists the full command chain from Stage 3 mosaics to the final picture. `scripts/l483_tone.py` reads any setting from a JSON file with `--settings` and repeats only the tone steps with `--components`.
