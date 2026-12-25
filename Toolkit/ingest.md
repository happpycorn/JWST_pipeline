# Search, download and calibrate

[Toolkit](README.md) · [Next step: single-band stacking](stacking.md)

Use a proposal ID, a resolvable target name or both. [Scout](../tools/scout.py) queries MAST and writes a task file. [The main driver](../main.py) reads it, downloads UNCAL exposures and runs calibration **through the single-band mosaic** with the current defaults.

## 1. Scout without replacing the active task file

Scout writes `pipeline_tasks.json` in its working directory. Use a fresh directory to keep the project's current selection intact. This Bash example queries proposal 5114. Substitute the proposal you need.

```bash
repo="$PWD"
run_dir="$(mktemp -d "$HOME/jwst-scout.XXXXXXXX")" &&
  (cd "$run_dir" && PYTHONPATH="$repo" "$repo/jwst_env/bin/python" \
    "$repo/tools/scout.py" --proposal 5114) &&
  test -s "$run_dir/pipeline_tasks.json" &&
  printf 'Review %s\n' "$run_dir/pipeline_tasks.json"
```

For a sky search, pass `--target "LHA 120-N 159" --radius 3` with or without the proposal. Radius is in arcminutes. Proposal-only searches use null coordinates and can include multiple fields. Keep `ra`, `dec` and `search_radius_arcmin` in the file. Missing the `ra` key invokes legacy name resolution.

## 2. Review before processing

- **Scout enables every row.** Set unwanted rows to `"enabled": false`. Keep a single active task per filter. To intentionally combine proposals for the same field, filter and instrument, the [downloader](../core/downloader.py) accepts a list of proposal IDs in one task.
- Check `target` against the intended output directory. The downloader scans existing `01_raw/*_uncal.fits` after download. Reusing a directory with a different selection can mix old files of the same band into the run.
- Verify `instrument` and the full filter name, including paired optics such as `F444W;F470N`. Quote that name in shell commands. A plain `F444W` task takes `PUPIL=CLEAR` exposures only: MAST also returns `F444W;F470N` for that query, and the [band check](../core/optics.py) drops it before download. The same check reads `FILTER` and `PUPIL` in every header before calibration and stacking. Skipped files are listed in the log and stay on disk. Scout counts represent grouped MAST records. Use actual exposure identifiers and FITS times for exposure accounting.
- Inspect [config.py](../config.py) for `ROOT_DIR`, `REFERENCE_DIR`, CRDS settings, scratch space and `PIPELINE_MAX_WORKERS`. Check `TARGET_NAME_EXCLUDE_SUBSTRINGS` (including the N159-specific `159S`), `CROP_DEC_RANGE` and `EXCLUDE_FILE_PATTERNS`. The downloader excludes target names **before** download and applies declination and filename cuts **after** download.

## 3. Run the reviewed selection

Use the same shell as step 1, or set `run_dir` to the directory of your reviewed task file. This command can download and process a large dataset.

```bash
jwst_env/bin/python main.py --tasks "${run_dir:?}/pipeline_tasks.json"
```

To process only named filters, add `--filters F115W F140M`. Explicit names override `enabled`, including disabled rows. The alternative [run_bands.py](../scripts/run_bands.py) retries failed bands, has a fixed five-filter default and does not write the main run manifest. Always give that script explicit filters.

## Verify the handoff

| Path under `<target>/<filter>/` | Check |
|---|---|
| `01_raw/*_uncal.fits` | Match detector files against the intended visits and exposures. |
| `02_stage1/*_rate.fits` | [Detector1](../core/pipeline12.py) reuses an existing rate file. Changes to calibration settings need a fresh run directory for a clean comparison. |
| `03_stage2/*_cal.fits` | Verify all four NIRCam amplifier slices per expected detector. The resume check only tests `amp0`. MIRI uses an unsplit file and goes through the legacy row correction path. |
| `04_stage3/*final_i2d.fits` | Inspect [stacking and background](stacking.md) before alignment. |

Keep the [Stage 1/2](../core/pipeline12.py) success and failure counts from the log. A partially successful batch can reach Stage 3. In `<target>/_run_manifests/run_*.json`, inspect each `band_status` entry and its detail even when the overall status is `complete`. The snapshot records selected tasks, options and configuration. Preserve the full task file separately for the search coordinates.
