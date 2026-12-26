# Projects and saved inputs

[Experience](../README.md) · [Toolkit](../../Toolkit/README.md) · [Trial template](template.md)

Paths in backticks below are on the external observation disk, relative to `ROOT_DIR`. Git links point to code or records. Archived paths may still be used by saved recipes.

| Target | Reopen here | Main lesson |
|---|---|---|
| IC 2163 + NGC 2207 | [Project record](ic2163-ngc2207/README.md), [wallpaper command](../../Toolkit/color.md#ic-2163-wallpaper) | In the shadows, show measured light with grain that matches the exposure. See [dark areas](../Topics/shadows.md). |
| [N159 / Proposal 5114](#n159) | [Version 55 guide](n159/README.md) | Keep star removal, per-band restoration and display stars separate. |
| [L483](#l483) | [Version 11 in the N159 order](l483/README.md), [recipe](../../targets/l483.py) | Check PUPIL as well as FILTER: the old F444W mosaic contains F470N exposures. |
| [NGC 5134](#ngc-5134) | [Pseudo-RGB projection](../../targets/ngc5134.py) | A high-background band can be useful as its own layer. |
| [Terzan 5 and NGC 6528](#crowded-fields) | [Crowded-field history](../Topics/background.md#crowded-fields-and-galaxies) | Inspect how many usable boxes and overlap constraints support a fit. |
| [SN 2025wny](#sn-2025wny) | Local LRGB inputs and diagrams | Check the reorganized data tree before trying to replay a run. |

Every target with a recipe is listed by `python -m targets`. What is still unsolved is in [open items](../open-items.md).

## N159

The adopted image uses **53D nebula + 54F stars**. Version 56 contains publication derivatives. For the final TIFF use [the replay](n159/README.md) and [hash list](n159/inputs.sha256). For a new restoration or palette, work back to the archived inputs below.

| Change | External starting point under `Proposal 5114/` | Record |
|---|---|---|
| Mosaic or relative levels | Per-filter `04_stage3/`, tests 09–12 and `13_N159_relative/` | [Seam tests](../Topics/background.md#relative-seam-correction-on-n159) · [nine-band inventory](n159/tasks.json) |
| Star subtraction | `40_N159_SL_WidePSF/models/`, `51B_N159_Full/recipe/` | [Removal and repair](../Topics/stars.md) |
| Per-filter recovery | `53_N159_BandPSF/bands/`, `PSF53.fits` in the parent directory | [53A versus 53B](../Topics/restoration.md) |
| Color or luminance | `53D_N159_AColorC/recipe/`, including its upstream references | [Color transfer](../Topics/color.md) |
| Star appearance | 35 measurements, 47 reference star layer, 53D nebula | [54F renderer](../../Toolkit/starfield.py) · [validation](n159/references.md) |

The local `00_N159_Guide/功能索引.html` links the versions. Its `55/N159_recipes_13-55.zip` preserves archived code. Follow [the dependency table](n159/processing.md) for required data and [lessons](n159/lessons.md) for decisions. The old ten-band canvas and the nine-band final grid differ.

## L483

Start from [version 11](l483/README.md), the final picture. It replaces the mixed F444W mosaic behind the layers described below.

Inspect [the row subtraction trials](../Topics/background.md#destriping-trials-on-l483) before changing self-blur. The six filters are F115W, F187N, F200W, F335M, F444W and F470N. F187N retained large rectangles. For display use the three continuum layers in `L483/06_NMF/`. Its `model_report.txt` records a 4493 × 4241 working crop. `06_NMF_with_stars/` is a useful control. See [fixed projection](../../Toolkit/separation.md) and [RGB assembly](../../Toolkit/color.md).

A [small saved comparison](l483-f187n-overlap.json) uses the six central slices of 96 in `L483/F187N/04_stage3/`. Ten common overlaps yielded graph residual RMS 0.05236 for the clipped median and 0.03081 for the mode. This checks the comparison tool on real pixels. It does not establish full-field flatness. To repeat on the same inventory, set `D` to the L483 directory.

```bash
jwst_env/bin/python -m telescopes.jwst compare-background "${D:?}/F187N/04_stage3" \
  --limit 6 -k 10 -o l483-overlap-new.json
```

## NGC 5134

The local `NGC 5134/_rerun_manifest_20260917T162647Z.json` records six completed bands and a historical setting of three deconvolution iterations. Inspect `06_NMF_RGB/model_report.json` and `model_basis.npz` together. F150W, F300M and F770W anchor the display colors. F200W and F335M constrain them. F2100W stays separate. Compare `06_NMF_RGB_with_stars/` and `_rerun_miri_comparison_20260918.png`. Run `python -m targets ngc5134 all` for this set. It cuts its own crops from `Work/R_*`, because `Work/cropped_R_*` were stretched in Siril after the layers were made.

## Crowded fields

Terzan 5's earlier storage and exclusions are historical. See [selection.py](../../telescopes/jwst/selection.py) for the old declination range and detector cuts. The data root retains `terzan5_*.log` files. Do not assume that the old observation tree is available. For NGC 6528 and Terzan 5, the [experiment record](../Topics/background.md#crowded-fields-and-galaxies) links the relevant code history and measurements.

## SN 2025wny

The local `SN 2025wny/` tree contains `SN2025wny_MethodA_LRGB_V2.fits`, its PNG and a poster. Look in `01_Final_Inputs/` for the separate deep L and per-telescope RGB layers, `02_Diagrams/` for comparison and band maps, `03_Raw_Data/` for archived F115W, F150W and F277W runs, and `04_Archive_Iterations/` for drafts. A verified copy, split by telescope, has been in `/mnt/d/Astronomy/SN2025wny/` since 2026-12-26. Use that one. The older manifest paths can predate the move. This is a file inventory. There is no verified end-to-end Method A replay in this checkout.
