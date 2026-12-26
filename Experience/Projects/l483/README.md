# L483 in the order of N159

[Projects](../README.md) · [Toolkit](../../../Toolkit/README.md) · [N159 version 55](../n159/README.md)

Version 07 (2026-12-24) rebuilds the six-band picture from the Stage 3 products. It follows the N159 order: relative background, star subtraction, per-band restoration, fixed-basis fit, luminance, colour over fixed luminance, rebuilt stars. The result and every layer are in `L483/07_N159_Order/`. Earlier versions in `L483/Output/` are unchanged.

Version 11 (`L483/11_Held_Highlights/`) is the final picture, chosen by the owner on 2026-12-25. The defaults of `python -m targets l483` reproduce it. It is 10 with the glow at the protostar held down as in 09. Version 10 (`L483/10_Clear_Contrast/`) is 09 with the same colour mix, more contrast and colour at filament scale. Version 09 (`L483/09_Sharp_Level/`) came before it. The owner preferred the tone of 07 but found its clouds softer than the old versions. 09 keeps that tone, adds real F200W detail, and turns the crop 1.86° so the spikes are level and the protostar is halfway up. A trial with a brighter protostar (`L483/08_BrightCore/`: HDR amount -0.03, GHS slope 3.6, white 45, shoulder 0.90) was set aside, since the core had only looked subdued on a dimmed screen. Its settings are in that folder's `Layers/settings.json`. The settings of 07 are in `07_N159_Order/Layers/settings.json`.

## What to know before reusing the data

- **`L483/F444W/04_stage3/` is not pure F444W.** It holds 12 exposures. Six of them (`02101`) have PUPIL F470N. They share FILTER F444W with the six real ones (`02105`, PUPIL CLEAR). The old mosaic, the reds of V1–V4 and the old H₂ layer inherit that mixture. Version 07 uses a restack of the CLEAR slices, saved as `Bands/L483_F444W_clear_i2d.fits`.
- **F187N keeps its rectangles.** Relative offsets against F200W lower the block spread on held-out sky but add new seams, so the original F187N goes into the fit. Its excess is fitted and never coloured.
- **F470N takes the relative offsets.** Held-out block spread against F444W fell from 0.041 to 0.015 MJy/sr. The jet did not change.
- **The centre of the protostar is filled in.** F444W and F470N are saturated there. The band files list measured pixels in the `OBSERVED` extension.

## Sharpness

At matched tone, detail below 0.8 px was 2.6 to 5.4 times stronger in V1–V4 than in 07 on the bow shock. Part of that was grain and column stripes. The rest was F200W, the sharpest band, which the 07 luminance used only through the component fit.

- **The fine filaments are real.** Away from stars, detail from 1.5 px up mostly correlates at 0.6 to 0.9 between separately exposed bands, and at zero when one is shifted. The restoration does not lower this. Below 1 px it is mostly noise, and at star sites the restoration only makes rings. `trusted` in [restoration.py](../../../Toolkit/restoration.py) drops those two parts.
- **`sharpen` in [tone.py](../../../Toolkit/tone.py) adds F200W detail** where it follows the long-wave cloud and exceeds its own noise. F187N, which never enters the luminance, confirms it: correlation 0.24 where most is added, 0.01 when shifted.
- **More is not better.** A looser noise limit put dark specks beside bright filaments.

## Softness was contrast

The owner still called 09 soft, "not a lack of detail", and showed an older sample. Measured on the same frame, detail was close. Two other things differed:

- **Colour was blurred.** N159 blurs the colour ratios by 54 px. On L483 that mixed the red H₂ filaments into the pale lobes. Colour variation below 8 px was half that of the sample. `chroma_fine` puts it back where the cloud is bright, and the sky and the protostar keep the wide blur.
- **Bright cloud was held down.** Lobes sat at 0.41 to 0.47 against 0.63 to 0.71 in the sample. Version 10 cuts the HDR compression and raises the 2 to 16 px contrast to about the level of the ESA/Webb release weic2503a.

The owner then noted that 09 was less overexposed. In 10 about 5100 starless pixels near the protostar had a channel above .98, against 1400 in 09. A plain rolloff also flattened the bright point into fog. `highlight` is shallow in the glow and steep at the top, so the point stays, and `ceiling` keeps colour below .97. Version 11 has no starless pixel above .98 and nearly the filament contrast of 10.

The owner likes the present colours. Use the sample and the release for contrast only.

## Differences from N159

| Step | L483 |
|---|---|
| Wavefront | O2024091501, 9.7 hours before the observation. Spikes at 1.86°, 61.86° and 121.86°, weak axis near 91.8° |
| Bright star at the upper right | Its core is off the mosaic at (4694, 4316). Each long spike is fitted on its own |
| Lower-right ray | Its star is too far away for the 60 arcsec model. A median profile along the ray is removed |
| Core widths | STPSF widened by 0.5–4%, checked on held-out stars |
| Warm layer | F470N excess instead of the F335M excess |
| Tone | `SETTINGS` in [tone.py](../../../Toolkit/tone.py) lists the N159 value beside each change. `MIX` in [l483.py](../../../targets/l483.py) holds the colour mix |

One error is worth remembering. The wide PSF was in detector pixels and the inner stamp in grid pixels. In the long-wave bands the outer wings were therefore four times too bright and left dark gaps in the spikes. Compare the measured and modelled spike by radius before tuning any factor.

## Known limits

A small patch of spike residue remains at the upper-right edge. The cropped files leave it out. The brightness of the corner star is an estimate, and F115W gives it no measurement. Display stars follow the N159 model and are not photometry. The faintest sky still holds weak lines from the detectors.

## Commands

Every value that belongs to L483 is in [targets/l483.py](../../../targets/l483.py). The functions are shared and live in [Toolkit](../../../Toolkit/README.md). Observations come from the target folder. New files go to `~/scratch/l483`, or to `--work`.

```bash
jwst_env/bin/python -m targets l483                  # list the steps in order
jwst_env/bin/python -m targets l483 all
jwst_env/bin/python -m targets l483 all --from nebula
```

| Step | Writes | Notes |
|---|---|---|
| `grid` | `grid/` | Reads the restacked F444W from `07_N159_Order/Bands/` and the other five from their `04_stage3/` |
| `offsets` | `offsets/` | F470N against F444W. The other bands are only checked |
| `models` | `psf/` | Needs [the STPSF environment](../../../README.md#run-locally). Then the wings to 60 arcsec |
| `stars`, `angles` | `stars/` | Catalog, list of bright stars and spike angles |
| `subtract` | `starfit/` | Slowest step. Name bands to run some of them |
| `starless` | `starless/` | StarNet v2 for Windows, then the repairs |
| `restore` | `restored/` | Measured core widths, 53A restoration, no correction at stars |
| `nebula` | `nebula/` | Components, luminance, colour. Repeat this one after a change of tone |
| `star_layer`, `picture` | `stars/`, `picture/` | Star layer, final TIFF and JPEG, levelled crop |

The programs were rewritten on 2026-12-26 and every step was compared with the files behind version 11. Up to the starless nebula the arrays are identical. The final 16-bit pictures differ by at most one count. Two inputs explain what a full recomputation can change:

- **Threads.** The star fit sums in another order with another number of linear-algebra threads. With 8 threads, the value in `config.py`, old and new code agree exactly. Version 11 used the default of 16. That moves the model of the star outside the frame by about 1% in its core, which lies off the data.
- **F470N PSF.** STPSF keeps the pixel scale of detector A5 when the detector is chosen before the filter. The saved F470N model has that error of 0.15% in scale. The new step always sets the filter first. The other five bands already did.
