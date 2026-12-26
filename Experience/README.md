# Experience

[Project home](../README.md) · [Toolkit](../Toolkit/README.md) · [Projects and saved inputs](Projects/README.md)

Look up the symptom first. Each topic links the evidence to the method currently available. Use the [original lab log](../NOTES.md) for historical settings and negative results. Its dated TODOs can describe superseded experiments.

| Question | Where to start | What to measure |
|---|---|---|
| Is a dark area missing coverage, a stripe, a seam or real structure? | [Background decisions](Topics/background.md) | Original footprints, signed neighboring-band contrast, split exposures, local jumps and broad gradients |
| Did subtraction leave wings or did rendering add a halo? | [Stellar trials](Topics/stars.md) | Compare the signed residual, repaired layer and star overlay separately |
| Are the recovered details repeatable? | [Restoration trials](Topics/restoration.md) | Effective PSF, negative rings, boundary behavior and noise at a fixed stretch |
| Do the shadows look crushed, smeared, grainy or artificial? | [Dark areas and grain](Topics/shadows.md) | Agreement between undenoised bands, grain by exposure depth and the outer fade |
| Can the color change without losing structure? | [Spectral models and color](Topics/color.md) | Loadings, reference luminance, RGB/Y, edge color and whole-frame shadow continuity |

What nobody has solved or tested yet is in [open items](open-items.md).

## Record the next experiment

Copy the [trial template](Projects/template.md) into a project note, then link the outcome from the relevant topic. Keep a recipe with the working data. Record enough to tell a rejected trial from the adopted one. If an operation works on another field, add its inputs, command, failure checks and a small test to the [Toolkit](../Toolkit/README.md).

For a quick history of a particular implementation, run the following from the repository root.

```bash
git log --oneline -- telescopes/jwst/graph_bg_matcher.py telescopes/jwst/destripe_selfblur.py telescopes/jwst/settings.py core/graph_bg_matcher.py core/destripe_selfblur.py config.py
git log --follow --oneline before-unify -- tools/compare_bg_stat.py   # programs from before the merge
```
