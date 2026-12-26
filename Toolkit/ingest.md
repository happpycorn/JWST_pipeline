# Search, download and calibrate

[Toolkit](README.md) · [Next step: single-band stacking](stacking.md)

Use a proposal ID, a resolvable target name or both. [Scout](../telescopes/jwst/scout.py) queries MAST and writes a task file. [The main driver](../telescopes/jwst/run.py) reads it, downloads UNCAL exposures and runs calibration **through the single-band mosaic** with the current defaults.

## 1. Scout without replacing the active task file

Scout writes the file given with `-o`, by default `pipeline_tasks.json`, and replaces an existing one. Give a new name to keep the current selection. Substitute the proposal you need.

```bash
jwst_env/bin/python -m telescopes.jwst scout --proposal 5114 -o "$HOME/jwst-5114.json"
```

For a sky search, pass `--target "LHA 120-N 159" --radius 3` with or without the proposal. Radius is in arcminutes. Proposal-only searches use null coordinates and can include multiple fields. Keep `ra`, `dec` and `search_radius_arcmin` in the file. Missing the `ra` key invokes legacy name resolution.

## 2. Review before processing

- **Scout enables every row.** Set unwanted rows to `"enabled": false`. Keep a single active task per filter. To intentionally combine proposals for the same field, filter and instrument, the [downloader](../telescopes/jwst/downloader.py) accepts a list of proposal IDs in one task.
- Check `target` against the intended output directory. The downloader scans existing `01_raw/*_uncal.fits` after download. Reusing a directory with a different selection can mix old files of the same band into the run.
- Verify `instrument` and the full filter name, including paired optics such as `F444W;F470N`. Quote that name in shell commands. A plain `F444W` task takes `PUPIL=CLEAR` exposures only: MAST also returns `F444W;F470N` for that query, and the [band check](../telescopes/jwst/optics.py) drops it before download. The same check reads `FILTER` and `PUPIL` in every header before calibration and stacking. Skipped files are listed in the log and stay on disk. Scout counts represent grouped MAST records. Use actual exposure identifiers and FITS times for exposure accounting.
- Inspect [config.py](../config.py) for `ROOT_DIR`, and [settings.py](../telescopes/jwst/settings.py) for the CRDS paths, scratch space and `PIPELINE_MAX_WORKERS`. Rules that drop exposures belong to the target: `SELECTION` in its file under `targets/` ([format and example](../telescopes/jwst/selection.py)). Without one, only `OFF-FIELD` pointings are dropped. The task `target` must equal a folder name in the `FOLDER` of that file, such as `Proposal 5114`. The downloader excludes target names **before** download and applies declination and filename cuts **after** download.

## 3. Run the reviewed selection

This command can download and process a large dataset.

```bash
jwst_env/bin/python -m telescopes.jwst run --tasks "$HOME/jwst-5114.json"
```

To process only named filters, add `--filters F115W F140M`. Explicit names override `enabled`, including disabled rows. Add `--attempts 3` to retry failed bands, for example after a network error.

## Verify the handoff

| Path under `<target>/<filter>/` | Check |
|---|---|
| `01_raw/*_uncal.fits` | Match detector files against the intended visits and exposures. |
| `02_stage1/*_rate.fits` | [Detector1](../telescopes/jwst/pipeline12.py) reuses an existing rate file. Changes to calibration settings need a fresh run directory for a clean comparison. |
| `03_stage2/*_cal.fits` | Verify all four NIRCam amplifier slices per expected detector. The resume check only tests `amp0`. MIRI uses an unsplit file and goes through the legacy row correction path. |
| `04_stage3/*final_i2d.fits` | Inspect [stacking and background](stacking.md) before alignment. |

Keep the [Stage 1/2](../telescopes/jwst/pipeline12.py) success and failure counts from the log. A partially successful batch can reach Stage 3. In `<target>/_run_manifests/run_*.json`, inspect each `band_status` entry and its detail even when the overall status is `complete`. The snapshot records selected tasks, options and configuration. Preserve the full task file separately for the search coordinates.
