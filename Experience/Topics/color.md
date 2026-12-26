# Separating spectral components, luminance and color

[Toolkit](../../Toolkit/README.md) · [Background](background.md) · [Restoration](restoration.md) · [Stars](stars.md) · [Dark areas and grain](shadows.md)

**If a color boundary looks broken, view luminance alone.** If it also breaks in grayscale, inspect the original bands, footprints, seam corrections and repair weights. If the grayscale is continuous, hold it fixed and compare chromaticity. This separated two problems in N159 that looked similar in RGB.

## Choose a model for the available filters

Review band order and Siril conversion tables before projecting. Save the fitted scales and basis alongside the input list. Reuse the same basis when comparing crops, full fields or images with stars.

| Target and implementation | Display layers and limitations |
| --- | --- |
| [L483](../../targets/l483.py) | Anchor the continuum at F115W, F335M and F444W. F200W adds a constraint near F187N. F187N and F470N excesses include broad-filter leakage in the model. Inspect the known F187N background blocks before using that layer. |
| [N159 / Proposal 5114](../../targets/n159.py) | Anchor at F115W, F300M and F460M. Fit F212N, F335M and F470N excesses. Only F335M excess contributed directly to the final display mix. The other two retained background artifacts. |
| [NGC 5134](../../targets/ngc5134.py) | Use F150W, F300M and F770W as blue, green and red anchors. Keep F2100W separate so its strong gradient cannot drive red. Run `python -m targets ngc5134 all`. |

The fixed templates are `Model` values for [unmix.py](../../Toolkit/unmix.py). Blind NMF is separate (`python -m telescopes.jwst nmf`). Check loadings before naming a layer. In [the old N159 fit](../../NOTES.md), the column labeled `H2_gas` loaded more strongly on F335M than F212N. A positive excess depends on the chosen continuum and background. Retain signed differences for interpretation.

L483 needs finite and positive values in all bands. N159 takes its scales from `cropped_starless_R_*.fits` and projects the full field with that basis and the coverage of the original `R_*.fits`. Check original coverage separately, and preserve original footprints through all [star removal](stars.md).

For [PCA](../../telescopes/jwst/pca.py), keep `pca_basis.npz` with means and standard deviations. Use `--additive` only for an additive residual projected on the same basis, so the mean is removed once. Independently stretching each score changes relative channel weights.

## Recombine detail and color

N159 53D used the detailed 53A luminance and smoother 53C chromaticity. Both inputs must share the same grid, orientation and display range.

1. Starting from 53A pre-denoise luminance, apply denoising, global stretch, highlight compression, local contrast and dark-cloud adjustments. Retain signed values until stretching. Inspect faint texture at 100% and shadow continuity at thumbnail size.
2. For stretched 53C RGB compute `Y_C = 0.39R + 0.43G + 0.18B`. At valid positive luminance compute `d = RGB_C / Y_C − 1`. Mask gaps and guard against division near black when adapting this to other images.
3. Form `RGB_D = Y_A + k × d`. Start with `k = Y_A` and reduce it uniformly only where channels would leave [0, 1]. Check that recomputed luminance still matches the target. Add the [display stars](stars.md) last.

The [processing record](../Projects/n159/processing.md) reports a 5.23% median rise in fine contrast over 53C across 12 windows. At the upper-left boundary, high-frequency red–blue variation fell from 0.03380 in 53A to 0.01363 in 53D. Both metrics include noise.

For the exact recipe, see the external `Proposal 5114/53D_N159_AColorC/recipe/`. Read `load.sh` for inputs from 43, 48 and 53, `tone.py` for luminance and `combine.py` for gamut handling. Run `bash recipe/run.sh "$HOME/n159-53d-trial"` from that version directory with an unused destination. Save `out/SL53D_stretched.fits` for the [version 55 render](../Projects/n159/README.md). The earlier Simple V2 experiment (`scripts/n159_simple_v2.py` at tag `before-unify`) depended on a manually stretched layer. Its parameters alone cannot recover those pixels.
