# How to diagnose an uneven mosaic

[Stars](stars.md) · [Restoration](restoration.md) · [Color](color.md) · [Historical notes](../../NOTES.md)

Start with the **linear, single-band mosaic** and the original exposure footprints. An apparently flatter preview can hide lost nebular emission. Keep the same sky crop, stretch, orientation and mask in every comparison. Look at the whole image and a native-resolution crop in Siril.

## Which pattern do you see?

1. **A dark patch at a coverage edge or inside a hole.** Check the observed footprint first. Current [alignment](../../telescopes/jwst/alignment.py) writes `FOOTPRINT` with `MASKTYPE=OBSERVED`. For older products, recover coverage from the pre-interpolation inputs. Some older aligned exports use zero for missing pixels. Inpainting and star removal can put finite values there. Keep signed science values within coverage.
2. **Many parallel lines.** Inspect a detector slice before projection. Rows can appear vertical on the sky. Compare row medians and the subtracted signal against the nebular profile. Start with the [L483 tests](#destriping-trials-on-l483).
3. **A rectangle following an amplifier, detector or visit.** Trace the matching offsets to the contributing exposures. If the defect already appears before matching, check upstream processing as in [Terzan 5](#crowded-fields-and-galaxies). Otherwise compare the two sides of the seam on common sky pixels. See [N159](#relative-seam-correction-on-n159).
4. **A smooth gradient or a suspicious narrowband excess.** Examine individual exposures and signed differences against a nearby band. Split the exposures and compare held-out areas before fitting any surface. If the gradient follows the sky across independent pointings, preserve it pending stronger evidence. A field full of emission may have no usable blank-sky reference.

## Current processing and checks

| Where | What the pipeline does | What to inspect |
|---|---|---|
| [Stage 1](../../telescopes/jwst/pipeline12.py) | Requests SIRS for reference-pixel correction. The extra science-pixel row estimator is disabled by default. | Check the run settings in the manifest against [settings.py](../../telescopes/jwst/settings.py). Older products can predate these defaults. |
| [Stage 3](../../telescopes/jwst/graph_bg_matcher.py) | Masks nonzero DQ, projects B onto A, estimates the mode of B − A on overlaps, then solves one additive constant per slice. The first slice sets the reference. | A disconnected graph of valid overlaps cannot determine relative levels between islands. Even a connected graph with small residuals can leave within-slice gradients. |
| [NIRCam Stage 3.5](../../telescopes/jwst/destripe_selfblur.py) | Joins available amplifier slices per detector, subtracts a masked Gaussian blur to estimate row residuals, then removes each row's median residual from the original. Defaults are σ = 64 px and 30 usable pixels per row. [Re-stacking](../../telescopes/jwst/mosaic.py) includes background matching again. | This step updates both `*_tweakreg.fits` and the coadd **in place**. Preserve an untouched branch for comparisons. Check `SBLUR` and `SBSIGMA`. A mixed completion state within a detector group requires investigation. |
| [MIRI Stage 3.5](../../telescopes/jwst/miri_selfblur.py) | Off by default. The optional column estimator checks agreement between opposite detector ends before subtracting narrow structure. | Compare both detector axes, split exposures and sky boxes. See [MIRI columns and a sky plane](../../Toolkit/stacking.md#test-miri-columns-and-a-sky-plane). |

In `04_stage3/_bg_offsets_cache_*.json`, match `input_signatures` to the actual slices. For schema v3, use `diagnostics.per_file` to find extreme offsets or weakly connected slices, then locate `worst_edges` on the sky. Check whether outliers share a visit or detector. The file signature uses name, size and modification time. Use separate working directories and distinct coadd names for algorithm comparisons so old pair, offset or projection caches cannot mask a change in settings.

To compare the overlap estimators on the same pixels, run [the comparison](../../telescopes/jwst/background_check.py) from the repository root with `STAGE3` set to a directory containing the tweakreg slices.

```bash
jwst_env/bin/python -m telescopes.jwst compare-background "$STAGE3" \
  -o background-comparison.json --limit 48 -k 10
```

Use a fresh report path. This reads the slices and writes only a report. Compare `rms_median` and `rms_mode` together with `n_pairs` and `n_slices`. A lower edge residual RMS measures internal agreement. A small subset can be disconnected or miss the problem area. For a full comparison use `--limit 0` and match `-k` to `BG_MATCH_K_NEIGHBORS`. Inspect the mosaic separately for lost extended emission.

## Crowded fields and galaxies

- **NGC 6528.** The old estimator rejected all 64 background boxes on a crowded slice. [Relaxing the allowed masked fraction](https://github.com/happpycorn/astro-pipeline/commit/e5f5c8fdff73812e2e4ef76cc16532d1d1fce4b4) addressed this failure.
- **Terzan 5, F115W.** A bright patch traced to large offsets on `jw05502004001`, detectors B1 and B3. The raw rates were comparable to another visit. One nominally successful background fit had only **2 of 64** valid boxes. The legacy code gained a minimum valid-box fraction. A [separate row estimator test](https://github.com/happpycorn/astro-pipeline/commit/6db354e94c0b44fa81956451e6dc9b489c3b9120) found that faint stellar wings biased the row median. On 43 slices, the extra pass raised mean over-subtracted area from 0.080% to 0.292%.
- **Terzan 5, F277W.** On 281 overlap pairs the mode reduced the graph residual RMS from 0.0956 to 0.0725 versus the clipped median. This supports the current [overlap statistic](../../telescopes/jwst/graph_bg_matcher.py). It says little about the best estimator for individual detector rows.
- **NGC 5134.** The 20th row percentile tried for dense star fields introduced a bias that varied with the local scatter across the galaxy. On 95 slices the median gave a normalized stripe metric of 0.31 versus 0.88 for the percentile. The [adaptive estimator](https://github.com/happpycorn/astro-pipeline/commit/80003d52d24ed87eab2c487e28504e93a29613f4) addressed this case but missed smoothly filled rows in L483.

## Destriping trials on L483

The [experiment log](../../NOTES.md) records successive decisions. Search for `DSTRPCON=-0.056` and `SELFBLUR_SIGMA`. The [September 7 decision](https://github.com/happpycorn/astro-pipeline/commit/3ee90ea62141e97e95987119e4b49979920f144c) supersedes the earlier proposal to enable skyloop.

| Trial | Result on the tested data |
|---|---|
| Legacy per-amplifier row subtraction | A bright F200W amplifier looked statistically clean. The removed offset correlated +0.77 with the nebula, leaving a trough about 1.7% deep. Systematic losses survived dithering. |
| Seven-row high-pass | Preserved slow detector drift along with the scene. F115W showed conspicuous vertical stripes after projection. |
| Skyloop, removed | Back-projecting and subtracting a coadd helped weak F115W. Across three F200W iterations, median residual correlation fell from 0.463 to 0.329 while the bright amplifier went from −0.024 to −0.289. Overcorrection grew and rectangles remained. Experimental only. |
| Mosaic mask and full-width variants | Masking improved the F200W example from +0.77 to +0.04. Bright rows with no sky still lacked a reliable offset. Full-width estimates reduced amplifier discontinuities. |
| SIRS and full-width self-blur | Adopted for six L483 bands. One rate-image test gave 0.01582 → 0.01171 for the sky stripe metric with SIRS. A separate slice test found roughly 83% suppression at σ = 64 px. Inspect broad residuals around 500 px and any structure aligned with the rows. F187N still showed large rectangles. |

## Relative seam correction on N159

**Changing the overlap matcher alone had little effect.** The F470N v3 trial used 192 slices and 996 effective constraints. Edge RMS was 0.0865. The low-frequency spread of signed excess fell only about 3%, with visible rectangles remaining. The test mosaic was set aside. Search for `F470N_bgv3_test_i2d.fits` in [the log](../../NOTES.md).

**Tests 09–12 separated level agreement from repeatability.** In trials 10–12 the exposure tests used one 512 × 512 area centered at (7500, 9500) on the F212N mosaic, observation `jw05114010002`. The two halves share detector and visit systematics.

The scripts of these tests, named `diagnose_n159_*` and `correct_n159_f212n_roi.py`, are in `scripts/` at tag `before-unify`.

| Test | Evidence and decision |
|---|---|
| 09 · Signed contrast | Compare three continuum assumptions on the larger crop. Agreement in sign can survive a shared background bias. Preserve negative differences. |
| 10 · Split exposures | Compare exposures 1+3 against 2+4. Constant adjustments brought the 212 contrast difference from −1.140 to +0.002 MJy/sr. Smoothed correlation stayed at 0.667. The negative F470N − F460M structure repeated in both halves. |
| 11 · Plane versus constant | Fit same-sky differences to exposure 1 on alternating 32 × 32 tiles. Held-out smoothed 212 correlation improved from 0.688 to 0.734. Fine structure barely changed. F470N showed no consistent gain. |
| 12 · Selective F212N correction | Only exposure 3 qualified for a plane. The F212N median difference improved from −1.007 to −0.012 MJy/sr, while MAD rose from 1.202 to 1.208. Kept as a local diagnostic. |

**Version 13 supplied relative offsets for display.** The fit, now in [seams.py](../../Toolkit/seams.py), used approximate amplifier footprints and a nearby continuum predictor, excluded bright regions, and reserved one fifth of spatial blocks. Only the additive footprint term was removed. The [final processing record](../Projects/n159/processing.md) describes how the offsets were reused.

| Held-out measure in MJy/sr | F212N with F210M | F470N with F460M |
|---|---:|---:|
| P90 − P10 of block medians of narrow minus nearby band | 1.411 → 0.250 | 0.580 → 0.074 |
| P90 absolute narrowband change over ~3″ across footprint transitions | 0.456 → 0.414 | 0.282 → 0.275 |

The broad variation fell much more than the local jumps. Real sky color, noise and geometry enter these measures. The [Spitzer check](../Projects/n159/references.md) tested large-scale brightness ordering only. Keep this correction separate from photometry and line-flux work.

### Saved evidence on the observation disk

The measurements above come from historical reports. Locations are relative to `Proposal 5114/`.

- `09_LineContrast_AB_crop/`, `10_LineContrast_split_half_roi/`, `10_LineContrast_split_half_offset_roi/`, `11_Background_CV_roi/` and `12_F212N_relative_bg_roi/` each contain `report.json`.
- In `13_N159_relative/`, inspect `F212N.json`, `F470N.json`, `*_compare.png` and `*_offset.fits`.
- The test coadd `F444W;F470N/04_stage3/Proposal 5114_F470N_bgv3_test_i2d.fits` sits beside the adopted `*_final_i2d.fits`. Select inputs by the full suffix.

For a new field, repeat the comparison across multiple regions and independent visits where possible. Record local jumps, large-scale signal loss and repeatability separately.
