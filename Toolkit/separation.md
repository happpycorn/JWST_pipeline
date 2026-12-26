# Separate continuum, features and variation

[Toolkit](README.md) · [Alignment](alignment.md) · [Model choices and failure cases](../Experience/Topics/color.md) · [RGB](color.md)

Use registered single-channel FITS on one grid. Check band identities, scaling, registration and common coverage. Retain Siril's `*conversion.txt` beside the sequence or in its parent directory so [band resolution](../telescopes/jwst/pca.py) can recover the original filters.

## Explore a new target

```bash
jwst_env/bin/python -m telescopes.jwst pca "${TARGET:?}" -i 05_Aligned \
  -p 'aligned_*.fits' -n 3 -o pca-trial-01
```

Use three or more bands here. [PCA](../telescopes/jwst/pca.py) reports loadings and component previews. Inspect the weights before naming layers. Keep `pca_basis.npz` to project another sequence using `--project-with`. Use `--additive` only for an additive residual so the original mean is removed once. Output files can be replaced in an existing directory.

PCA's default validity test rejects nonfinite values and zeros in any input. It reads primary data and can accept interpolated pixels. Check the original `FOOTPRINT` separately and mark missing support in working copies before fitting. For a compatible sequence, `--mask-from` can supply an original file pattern.

## Fit known components

[unmix.py](unmix.py) fits fixed templates: a continuum through anchor bands and one excess per feature band. Describe the bands of a target in a `Model` in its file under `targets/` and call `unmix.run`. Coverage comes from the original images, never from the starless ones.

| Target | Model | Check |
|---|---|---|
| [L483](../targets/l483.py) | Three continuum anchors and two excess layers, with filter leaks | The excess of F187N and F470N carries background blocks |
| [N159](../targets/n159.py) | Three continuum anchors and three excess layers | Fit the scales on `cropped_starless_R_*`, then project the full field on that basis |
| [NGC 5134](../targets/ngc5134.py) | Three display anchors plus F2100W alone | `python -m targets ngc5134 all`. Keep the long-wave gradient separate |
| [IC 2163](../targets/ic2163.py) | Young, disk and old stars, dust and warm excess, from [components.py](components.py) | `python -m targets ic2163 layers` |

Use the same basis for the crop, the full field and the version with stars. A positive excess is conditional on the fitted continuum and offsets. Keep signed diagnostics for background assessment.

## Blind separation

`python -m telescopes.jwst nmf TARGET --recipe recipe.json` separates bands without fixed templates. The recipe names the seeds, and [nmf.py](../telescopes/jwst/nmf.py) documents its format with L483 as the example. Validate the seeds, loadings and reconstruction before interpreting any component. `--project-with` reuses a saved basis.
