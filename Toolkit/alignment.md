# Cross-band alignment

[Toolkit](README.md) · [Single-band stacking](stacking.md) · [Separation](separation.md) · [Stars](stars.md)

Use [run_alignment_job.py](../scripts/run_alignment_job.py) when every selected filter has exactly one `<target>/<filter>/04_stage3/*final_i2d.fits`. It reads those files directly. A separate deconvolution product does not enter this step automatically.

## Make a new WCS projection

Set `run_dir` to the directory containing your reviewed `pipeline_tasks.json` from [ingest](ingest.md). Choose filters present in that file. Use a fresh output directory for every comparison. The command creates that directory and refuses to reuse it.

```bash
jwst_env/bin/python scripts/run_alignment_job.py F115W F140M \
  --tasks "${run_dir:?}/pipeline_tasks.json" --output-dir "$HOME/jwst-alignment-trial-01"
```

Omitting the positional filters uses `enabled: true` rows. Explicit names override that switch. `--all` includes disabled rows and cannot be combined with positional filters. For a paired filter use a quoted name such as `'F444W;F470N'`.

Without `--output-dir`, output goes to `<target>/05_Aligned/`. Existing selected files can be replaced. Extra aligned filters block the run unless `--allow-stale` is given. Mixing runs can invalidate downstream glob-based input selection.

[The alignment code](../core/alignment.py) computes a union canvas at the finest input pixel scale. Adding or removing a filter can change both the WCS and the shape. Check the printed memory estimate for a single float64 plane and budget for multiple working arrays.

## Decide whether to refine

Start with WCS reprojection. Inspect centroids of shared, unsaturated stars at the center and corners. Bright knots in different filters can be physically distinct. If you find a coherent residual offset, repeat in a new directory with `--refine --reference F140M` for a selected reference filter. Omitting `--reference` uses the first selected filter.

Refinement checks maximum displacement across the canvas, rotation, scale and match RMS against [the configured limits](../config.py). The defaults are 3 px, 0.10°, 0.002 fractional scale change and 1 px RMS. A rejected match falls back to the WCS projection. Preserve the log to see which transforms were accepted. `ALNREFIN` records whether refinement was enabled.

## Verify before handing off

- In `alignment_manifest.json`, require `status: complete`. Verify `filters`, `inputs`, `outputs`, `refine_enabled`, `reference_filter` and any `stale_outputs_allowed`.
- Each `aligned_<filter>.fits` has a primary image with common WCS and a compressed `FOOTPRINT` extension. For `MASKTYPE=OBSERVED`, a value of 1 marks finite coverage after reprojection and before hole repair. Old masks can use a different convention.
- The default `ALIGNMENT_PRESERVE_NAN` leaves exterior gaps as NaN. Internal holes may have Gaussian estimates in the primary image. Use `FOOTPRINT` alongside finite-value tests. Intersect the required bands' masks for comparisons that require common coverage. Carry those masks through [star removal](stars.md) and [color work](color.md).
- Compare an identical star crop and an edge crop in each band. For quantitative error or DQ checks, return to the calibrated exposures.

The nine-filter [N159 task file](../Experience/Projects/n159/tasks.json) is suitable for checking the archived Stage 3 inventory. The [version 55 reconstruction](../Experience/Projects/n159/README.md) uses saved layers derived on its own final grid.
