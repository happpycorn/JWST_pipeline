# Removing stars and rebuilding the display star field

[Toolkit](../../Toolkit/README.md) · [Background](background.md) · [Restoration](restoration.md) · [Color](color.md) · [N159 reconstruction](../../N159.md)

**Start by hiding the display stars.** If a halo remains, inspect the individual bands before sharpening. If it disappears, keep the nebula fixed and adjust the rendered star field. The measured subtraction model, the small restoration kernel and the final star appearance serve three different purposes.

## Subtraction and repair

1. Save each linear band, its WCS and the observed footprint before interpolation. Keep a separate repair mask. A finite value after StarNet can be an estimate in a gap. A zero can be clipped noise. Check how the input [alignment](../../PIPELINE.md) recorded coverage.
2. Select bright stars against different backgrounds. Fit center, orientation and amplitude per band. Check the **signed** residual before imposing a floor or filling cores. A dark ring can be over-subtraction. A spike that fades and reappears can indicate a short model or an abrupt transition to the outer wings.
3. Compare the spike axis with both flanks in several radial intervals. Keep the downstream repair identical. In [N159 39 → 40B](../../n159/PROCESSING.md), extending the wings reduced the median absolute contrast across six stars from 2.56 to 1.47 at 220–480 output pixels. At 1500–1750 pixels it rose from 1.93 to 2.00. Inspect the far end separately. These are display diagnostics.
4. Only then compare core estimation, StarNet and residual repair. If relying on additive layers, test `starless + stars − original` on observed pixels **in every band**, in matching linear units. The [Stage 6 log](../../NOTES.md) records an F187N star mask reaching 5526.9 after the starless image hit the upper limit. A successful F115W check missed this.

### Where the removal code lives

The archived [three-band experiment](../../scripts/n159_stars.py) reads existing Siril and StarNet pairs on a fixed canvas. For the later nine-band approach, inspect these files under the **external** `Proposal 5114/` tree.

| Location | What to recover |
| --- | --- |
| `40_N159_SL_WidePSF/` | `models/`, signed checks, profiles and `Compare_39_40.html`. The 40B trial joined the core and wide model at 3.7–5.4 arcsec and tapered at 55–60 arcsec. |
| `51B_N159_Full/recipe/` | Read `run.sh` and `stage.sh` for inputs, `forward.py` and `clean.py` for projection and subtraction, `batch.py` and `net.py` for grouped StarNet v2 processing, then `repair.py`. The scripts depend on local files and Windows StarNet. |
| `53_N159_BandPSF/bands/` | Saved starless inputs for [restoration](restoration.md). Preserve `repair.fits` and `blue.fits` separately from the nine filter images. |

## Adding stars once

N159 trial 54 varied one source against fixed neighbors. Variant F matched the preferred blue-white reference while increasing the warm star's half-contrast radius from 13.9 to 24.4 display pixels. [Trial measurements](../../n159/REFERENCES.md) describe the stretched image. Version 55 applied F to all sources, including those outside the crop. Inspect overlapping wings again in dense groups.

For a replay, set `D` to the external proposal directory with the [three saved inputs](../../N159.md). Run from the repository root with a fresh output path.

```bash
jwst_env/bin/python -m n159 "${D:?Set D to the Proposal 5114 directory}" \
  "$HOME/n159-yellow-check" --crop 3424 5411 1080 768 \
  --verify "$D/55_N159_Global54F/N159_55_54F.tif"
```

Repeat with a new path and `--crop 4340 4680 1200 800` for the dense field. The [renderer](../../n159/__main__.py) verifies decoded RGB16 pixels against the unrotated original. Omit `--verify` for intentional edits. The [star model](../../n159/stars.py) and [spike geometry](../../n159/render.cpp) assume this catalog, orientation and scale. Refit them for a new field.

Screen the separately stretched layers once per channel with `sky + (1 − sky) × stars`. Use the **starless** 53D FITS as sky. Its companion TIFF already contains V6 stars.
