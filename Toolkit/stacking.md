# Single-band stacking and background checks

[Toolkit](README.md) · [Ingest](ingest.md) · [Background experiments](../Experience/Topics/background.md) · [Alignment](alignment.md)

**Goal.** Produce one `<target>/<filter>/04_stage3/*final_i2d.fits` with a consistent sky level across overlaps, while retaining genuine gradients. A featureless background is a poor success criterion for a field full of emission.

## Run one band

Set `run_dir` to the directory containing your reviewed `pipeline_tasks.json` from [ingest](ingest.md). The [main driver](../main.py) command below selects F115W even if disabled and includes download and calibration when there is no existing Stage 3 product.

```bash
jwst_env/bin/python main.py --tasks "${run_dir:?}/pipeline_tasks.json" --filters F115W
```

One existing final mosaic skips the entire band. Multiple matches block processing. For a Stage 3-only trial, [run_stage_3(target, task)](../core/mosaic.py) is the Python entry point for existing `03_stage2/*_cal.fits`. Import `config` before `core.*`. This entry point stops after the first coadd. It skips an existing final product and can reuse registered slices.

## What the driver does

1. [TweakReg](../core/mosaic.py) uses `TWEAKREG_ABS_REFCAT` (default Gaia DR3) and writes `04_stage3/*_tweakreg.fits`. Check for missing, stale or unrelated slices. The [band check](../core/optics.py) skips slices taken through other optics, such as `PUPIL=F470N` in an `F444W` folder. Mosaics made before 2026-12-24 did not have this check. Review source counts and inspect stellar alignment at the edges as well as the center.
2. [Graph matching](../core/graph_bg_matcher.py) masks nonzero DQ, projects overlapping pairs, estimates the mode of their signed differences and fits a constant offset per slice. The first slice anchors the relative solution. Disconnected graphs fail because their relative levels are unknown.
3. [The coadd](../core/mosaic.py) interpolates each slice onto a common WCS, feathers its edges and computes a weighted mean after 3σ clipping with a MAD scale. This is a custom stack. The standard Image3 resampling step is disabled. The final FITS contains the image and WCS in the primary HDU. Keep the calibrated files for their DQ and error arrays.
4. [NIRCam self-blur](../core/destripe_selfblur.py) groups slices by detector, estimates row offsets from high-frequency residuals, **updates the registered slices in place** and repeats the coadd. It scans all `*_tweakreg.fits` in the directory and applies the same selection as Stage 3: matching `FILTER` and `PUPIL`, `TARGET_NAME_EXCLUDE_SUBSTRINGS`, `CROP_DEC_RANGE` and `EXCLUDE_FILE_PATTERNS`. Keep only the intended slices in the working copy. Check `SBLUR` and `SBSIGMA` on the slices and final mosaic.

In [config.py](../config.py), the NIRCam defaults use SIRS, disable the older Stage 1 amplifier correction and enable self-blur with `SELFBLUR_SIGMA=64` and `SELFBLUR_MIN_ROW_PIX=30`. For memory pressure, review `CHUNK_SIZE_LIMIT_MB`, `COADD_REPROJECT_WORKERS` and free space in `COADD_TMP_DIR`. Keep scratch on a native Linux filesystem under WSL.

## Background checks

Compare the same crop with the same stretch across the original band, neighboring filters, detector boundaries and coverage. Keep signed differences.

| Symptom | Check first |
|---|---|
| Fine bands parallel to detector rows | Inspect the detector residuals, SIRS settings and self-blur completion flags. |
| Rectangular jumps at tile or amplifier edges | Inspect the graph solution and pair residuals. Repeating row correction cannot solve a constant offset. |
| Dark patch near a coverage edge | Inspect the original mosaic and the later [alignment footprint](alignment.md). Interpolation can hide missing data. |
| Smooth cloud gradient disappears after correction | Compare independent exposure halves and held-out regions. Check for lost extended emission even if the fit residual falls. |

For a multi-slice run, inspect the matching `04_stage3/_bg_offsets_cache_*.json`. In `diagnostics`, compare `per_file` offsets and degrees, `worst_edges` and the residual distribution. A low degree means few constraints. A small residual measures internal agreement and leaves the sky level uncertain. N159's [split-half](../scripts/diagnose_n159_split_half.py) and [held-out background](../scripts/diagnose_n159_background_cv.py) tests are target-specific examples.

To compare the old clipped median and the mode on the same overlapping pixels, set `stage3` to a directory containing registered slices and `report` to a fresh JSON path. [The comparison](../tools/compare_bg_stat.py) estimates both solutions without rewriting the FITS.

```bash
jwst_env/bin/python tools/compare_bg_stat.py "${stage3:?}" \
  --output "${report:?}" --limit 48 --k 10
```

This example uses up to 48 slices nearest the field center. Use `--limit 0` for all slices. Check `BG_MATCH_K_NEIGHBORS` and `BG_MATCH_STAT_*` in the production configuration before interpreting a difference. See [the experiment record](../Experience/Topics/background.md) for known failures.

## Restart or change settings

- **Interrupted after Stage 3.** Verify the registered slice inventory and preserve a copy before using `--resume-postprocess` on the affected filter. This flag also runs any configured deconvolution and cleanup. Check `CLEANUP_DRY_RUN`. A detector with mixed self-blur flags needs recovery from consistent slices.
- **Changed inputs or parameters.** Use an isolated working tree of data with a distinct target directory and fresh scratch. Offset and pair caches key on filenames, sizes and modification times. They omit tuning parameters. Interrupted projection caches key on filenames, canvas shape and WCS. Neither cache can establish that two experimental recipes are equivalent.

## Check a dark region in a MIRI mosaic

The Stage 1 extra row correction now obeys `DESTRIPE_STAGE1_ENABLED` for unsplit exposures as well as NIRCam slices. Earlier runs may have modified MIRI RATE data in place while the manifest recorded the setting as disabled. Check the RATE primary header for `DESTRIPE=T`. Changing the setting cannot undo subtraction in an existing RATE. Use a fresh output directory and start from UNCAL to exclude it. The later `SELFBLUR_ENABLED` switch is independent.

The [IC 2163 diagnostic](../scripts/ic2163_miri_check.py) needs the two local runs and the original MAST mosaics. It uses fixed locations on this field, including a detector patch specific to the second visit. Run from the project root with a new output directory. The RATE files of both runs and the V1 CAL files were deleted on 2026-12-24, so rebuild them from UNCAL first. The saved result is in `02_miri_local_v2/QA`.

```bash
root='/mnt/c/Users/happp/Documents/JWST/IC 2163 + NGC 2207'
jwst_env/bin/python -m scripts.ic2163_miri_check "$root" "$HOME/ic2163-row-audit"
```

Read `comparison.png` with `measurements.json`. The figure uses a common stretch per filter after one scalar brightness shift and smoothing. The measurements use unsmoothed WCS-resampled data at common valid positions. The paired CAL check precedes self-blur and isolates effects already present before stacking. See the [project record](../Experience/Projects/ic2163-ngc2207/README.md).

## Test MIRI columns and a sky plane

NIRCam keeps the full-width row estimator. With `SELFBLUR_ENABLED=True`, MIRI now skips Stage 3.5 unless the individual task has `"miri_selfblur": "columns"`. Use `"instrument": "MIRI/IMAGE"`, `DESTRIPE_STAGE1_ENABLED=False` and fresh unsplit MIR_IMAGE files in a separate target. Inspect the upstream RATE flags too. [Column estimation](../core/miri_selfblur.py) masks nonzero DQ and bright structure, estimates narrow residuals with σ = 10 px, requires 128 good samples per column and removes the broad profile. The two ends of the detector must agree above r = 0.2. Check SCI keywords `SBAXIS`, `SBCORR` and `SBAPPLY`. `SBLUR` records completion even when the correction is zero. This mode changes registered slices and repeats matching and stacking in place. Keep a clean branch.

The following controlled IC 2163 replay fixes the V2 offsets, rejection and weights to isolate the column change. It uses both old local mosaics, the V2 registered slices and offset caches, proposal 6553 I2Ds, the HST V9 F555W WCS and V6 Gaia table. The reference grid and sky cuts are field-specific. Run from the repository root. Use a new working directory for each run. The V2 registered slices were deleted on 2026-12-24. Rebuild them from UNCAL before running it. The saved outputs are in `03_miri_columns_v3` and `04_miri_flat_v4`.

```bash
root='/mnt/c/Users/happp/Documents/JWST/IC 2163 + NGC 2207'
work=$(mktemp -d "$HOME/ic2163-miri.XXXXXXXX")
py=jwst_env/bin/python
"$py" -m scripts.ic2163_background project "$root" "$work/grid"
"$py" -m scripts.ic2163_background evaluate "$root" "$work/grid" "$work/stats"
"$py" -m scripts.ic2163_column_trial "$root" "$work/columns"
"$py" -m scripts.ic2163_background compare "$root" "$work/grid" "$work/stats" "$work/columns"
"$py" -m scripts.ic2163_background_views "$work/grid" "$work/stats"
"$py" -m scripts.ic2163_flatten "$root" "$work/grid" "$work/columns" "$work/flat"
"$py" -m scripts.ic2163_flat_views "$work/grid" "$work/flat"
```

Review `stats/comparison.json` and `stats/stripes.png` alongside `flat/QA/background.png`, `locations.png` and `measurements.json`. Exposure counts on the diagnostic grid precede feathering and rejection. The odd/even averages test repeatability. The official mosaic shares inputs with the local runs. Confirm that the sky boxes avoid faint emission before adopting the plane. Treat the output zero level as relative. Add `BG_MODEL` back to the primary array to recover the column trial within float precision. The two plotting commands use the Windows Microsoft JhengHei font through WSL.
