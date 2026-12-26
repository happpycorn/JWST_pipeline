# Dark areas, grain and the outer fade

[Toolkit](../../Toolkit/README.md) · [Background](background.md) · [Color and contrast](color.md) · [Restoration](restoration.md)

**Black is better than invented detail.** A dark area looks generated when it is smoother than its exposure allows, or shows structure the exposure could not record. These notes come from eight finished versions of the [IC 2163 + NGC 2207 wallpaper](../Projects/ic2163-ngc2207/README.md), judged by eye by its owner and then measured.

## Find the cause before changing the curve

| What you see | Check | What it was on IC 2163 |
|---|---|---|
| A break between dark sky with and without faint cloud | Follow single bands across the exposure edge, then repeat after each processing step | The bands differed by only 0.002–0.006 there. The nonnegative component fit broke faint light into patches, and the final toe crushed the rest to black. |
| A spiral arm that looks cut off | Compare the fade in bands from different telescopes | Both HST bands dimmed before the edge and did not jump across it. MIRI showed thin dust continuing outward, drawn too dark. |
| Smeared areas beside grainy ones | Divide the grain by that of the undenoised data, separately for shallow and deep exposure | GraXpert had changed only the shallow 42% of the frame. With half its grain returned, that part still had 76–89% of the original. |
| Orange and blue blotches in faint light | View the fitted components alone | Fit errors at low signal. |

The first two guesses here, a clipped sky and an HST seam, were both wrong. Measuring each step separately found the cause.

## Decide whether faint structure is real

Compare bands that were neither denoised nor deconvolved. In F555W and F814W, structure at 1–2.5 arcsec agreed (r = 0.75), while structure below 0.4 arcsec did not (r = 0.04–0.09). The broad glow was safe to show. Brightening the fine texture would have amplified noise. Faint MIRI dust passed the same test: F770W against F1130W gave r = 0.90–0.99, and against F1500W 0.71–0.98.

Two bands from one instrument can share flat-field or background errors. Agreement between telescopes is stronger evidence.

## What worked

The functions are in [luminance.py](../../Toolkit/luminance.py), except `calm`, which is in [color.py](../../Toolkit/color.py). The settings in [ic2163.py](../../targets/ic2163.py) fit this target.

1. **Use measured light in the dark.** `faint` replaces the component model with signed band sums at low signal. Bright areas and compact sources keep the model.
2. **Lift the floor slightly and remove the toe.** A small constant floor avoids dead black without inventing contrast.
3. **Slow the fade with broad light only.** `halo` raises only the large-scale outer starlight, so grain is not amplified. This is a display choice. The measured light falls more steeply.
4. **Return the removed grain, then set its level.** Keep `original − denoised` as a file. All of it matched the exposure (95–105%) but looked rough on a desktop. The final version returns 35% and applies a partial Gaussian that skips stars, clusters and thin dust. At 4K the grain fell by 32–36%.
5. **Limit returned grain in chip gaps.** Otherwise the outline of the mosaic becomes visible.
6. **Calm color only where the image is smooth and faint.** The first version of `calm` turned orange background galaxies blue and washed out pink dust.

## What failed

- A second denoise on the shadows followed by a curve that lifted them. It was rejected at once as looking like AI.
- Crushing the sky to hide edges. The edge moved to wherever faint cloud began.
- Measuring grain only in areas the denoiser had not touched. That made the result look correct when it was not.

## How to review

- Multiply the shadows by 4 to find breaks and outlines, then judge the unmodified picture. A flaw visible only at ×4 may not need fixing.
- Judge grain at the size it will be shown. Downsampling to 4K removes some of it. Remote desktop compression can hide or exaggerate it.
- Change one or two things per version and keep the older version beside it.
