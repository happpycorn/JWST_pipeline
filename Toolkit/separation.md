# Separate continuum, features and variation

[Toolkit](README.md) · [Alignment](alignment.md) · [Model choices and failure cases](../Experience/Topics/color.md) · [RGB](color.md)

Use registered single-channel FITS on one grid. Check band identities, scaling, registration and common coverage. Retain Siril's `*conversion.txt` beside the sequence or in its parent directory so [band resolution](../core/pca.py) can recover the original filters.

## Explore a new target

```bash
jwst_env/bin/python scripts/run_pca.py --object "${TARGET:?}" -i 05_Aligned \
  -p 'aligned_*.fits' -n 3 -o pca-trial-01
```

Use three or more bands here. [PCA](../scripts/run_pca.py) reports loadings and component previews. Inspect the weights before naming layers. Keep `pca_basis.npz` to project another sequence using `--project-with`. Use `--additive` only for an additive residual so the original mean is removed once. Output files can be replaced in an existing directory.

PCA's default validity test rejects nonfinite values and zeros in any input. It reads primary data and can accept interpolated pixels. Check the original `FOOTPRINT` separately and mark missing support in working copies before fitting. For a compatible sequence, `--mask-from` can supply an original file pattern.

## Reuse a tested band set

These examples assume the saved target-specific `Work/` sequences and unused trial output names.

```bash
jwst_env/bin/python scripts/run_nmf.py -t L483 --model rgb-narrow -o trial-l483
jwst_env/bin/python scripts/run_nmf.py -t 'Proposal 5114' --model rgb-feature -o trial-5114
jwst_env/bin/python scripts/run_ngc5134_rgb.py --output trial-5134
```

| Target | Model | Check |
|---|---|---|
| [L483](../scripts/run_l483_rgb_narrow.py) | Three continuum anchors and two excess layers | `starless_cropped_R_*.fits`, then `cropped_R_*.fits` with `--project-with trial-l483` for a matched control |
| [N159](../scripts/run_n159_constrained_nmf.py) | Three continuum anchors and three excess layers | `cropped_starless_R_*.fits` for scales. Full `starless_R_*.fits` needs the saved basis and original `R_*.fits` |
| [NGC 5134](../scripts/run_ngc5134_rgb.py) | Three display anchors plus F2100W | Use its dedicated launcher. Keep the long-wave gradient separate |

[Auto mode](../scripts/run_nmf.py) recognizes the exact names `L483` and `Proposal 5114`. Other names take the blind path. [Blind recipes](../core/nmf.py) have band-specific assumptions and a fallback recipe. Validate the seeds, loadings and reconstruction before interpreting any component. A positive excess is conditional on the fitted continuum and offsets. Keep signed diagnostics for background assessment.
