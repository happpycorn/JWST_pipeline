# What each module does

[Toolkit](README.md) · [Open items](../Experience/open-items.md)

Look here before writing a function. If something close exists, give it a parameter. A second version is justified only when the result must differ, and then its module says why.

## Shared by every telescope

| Job | Module | Notes |
|---|---|---|
| Common grid, affine resampling | [resample.py](resample.py) | Signed linear pixels stay as they are |
| Read and write bands on a grid | [layers.py](layers.py) | [starcheck.py](starcheck.py) `read` also understands the HST and MIRI layouts |
| Catalog stars, shift between bands | [starcheck.py](starcheck.py) | Gaia table, positions, widths |
| Rectangular steps between amplifiers | [seams.py](seams.py) | Compares a band with a nearby one. N159 and L483 |
| Uneven sky between camera chips | [chipsky.py](chipsky.py) | Few additive terms, with held-out checks |
| Bad pixels, gaps and missing corners | [repair.py](repair.py) | [groups.py](groups.py) finds what only one exposure group added |
| Theoretical JWST PSF | [stpsf_models.py](stpsf_models.py) | Run with `stpsf_env`. `stamp` and `pupils` |
| Wide PSF wings and restoration kernels | [psf.py](psf.py) | |
| Find stars and measure them | [starfind.py](starfind.py) | Whole catalog with blends and spike angles |
| Subtract many bright stars | [starfit.py](starfit.py) | Wings to 60 arcsec, StarNet, smooth repair |
| Split a few foreground stars from a galaxy | [starlayer.py](starlayer.py) | Bleed trails, ghosts, saturated cores |
| Draw a star field from a catalog | [starfield.py](starfield.py) | N159 54F profile. Angles and levels are parameters |
| Continuum and feature layers | [unmix.py](unmix.py) | One `Model` per target |
| Young, disk and old stars, dust | [components.py](components.py) | Galaxies with optical and infrared bands |
| Restoration, 53A and 53B | [restoration.py](restoration.py) | `trusted` keeps what other bands confirm |
| Mild deconvolution with a field PSF | [deconvolve.py](deconvolve.py) | MIRI |
| One star profile for several cameras | [matched.py](matched.py) | HST |
| Noise reduction | [denoise.py](denoise.py) | Starlet and GraXpert, both aware of exposure depth |
| Tone and color of a nebula | [tone.py](tone.py) | N159 51B and 53D order |
| Tone of a galaxy with faint light | [luminance.py](luminance.py) | Keeps signed faint light and measured grain |
| Color operations | [color.py](color.py) | sRGB curves, luminance transfer, Screen, palettes |
| Stars over the picture, crop, export | [finish.py](finish.py), [export.py](export.py) | |
| C++ kernels | [native.py](native.py), [cpp](cpp/) | Compiled on first use, cached outside the repository |

## JWST: `python main.py`, `python -m core`

| Job | Module |
|---|---|
| Search MAST and write a task file | [scout.py](../core/scout.py) |
| Which exposures belong to a band, and to a target | [optics.py](../core/optics.py), [selection.py](../core/selection.py) |
| Download, stages 1 and 2 | [downloader.py](../core/downloader.py), [pipeline12.py](../core/pipeline12.py) |
| Exposure levels, mosaic | [graph_bg_matcher.py](../core/graph_bg_matcher.py), [mosaic.py](../core/mosaic.py), [background_check.py](../core/background_check.py) |
| Row and column stripes | [destripe_selfblur.py](../core/destripe_selfblur.py), [miri_selfblur.py](../core/miri_selfblur.py) |
| Pattern fixed to the MIRI detector | [detector_sky.py](../core/detector_sky.py) |
| Bands onto one canvas | [alignment.py](../core/alignment.py) |
| Richardson–Lucy, PCA, blind NMF | [deconv.py](../core/deconv.py), [pca.py](../core/pca.py), [nmf.py](../core/nmf.py) |

## Hubble: `python -m hst`, with `~/HST/hst_env`

| Job | Module |
|---|---|
| Check the downloaded files | [inventory.py](../hst/inventory.py) |
| Cosmic rays per exposure group, and in short stacks | [groups.py](../hst/groups.py), [cosmics.py](../hst/cosmics.py) |
| Position of each group | [align.py](../hst/align.py) |
| Drizzle single chips onto the final grid | [grid.py](../hst/grid.py), [project.py](../hst/project.py) |
| Star widths, sky tiles, sky constants | [measure.py](../hst/measure.py), [psf.py](../hst/psf.py), [sky.py](../hst/sky.py), [background.py](../hst/background.py) |
| Mosaic of several cameras | [combine.py](../hst/combine.py), [edges.py](../hst/edges.py), [borders.py](../hst/borders.py) |
| Independent halves, noise, denoising | [halves.py](../hst/halves.py), [denoise.py](../hst/denoise.py) |

## How the versions were merged on 2026-12-26

The old code had 1,114 functions in about 28,000 lines, spread over two repositories. Names repeated across files covered 527 of them, and 43 were near copies. The new code has COUNT functions in about LINES lines.

| Operation | Versions found | Kept |
|---|---|---|
| Star renderer | N159 `n159/`, four older N159 scripts, L483 copy | One, with angles, palette and levels as parameters |
| Spectral fit | `run_nmf` helpers, N159, L483 and NGC 5134 copies | `unmix.py`. The zero and coverage rules that differed became options |
| PSF stamp | `make_psf.py`, L483 `psf.py` | `stpsf_models.py`, always filter before detector |
| Seam correction | N159 and L483 | `seams.py` |
| Restoration | 53A/B in Toolkit, L483 trust version | `restoration.py` |
| Tone | N159 recipes 51B and 53D, L483 `tone` | `tone.py`. IC 2163 stays apart, because it must not lift contrast of faint grain |
| Exposure selection | Three filters in the downloader, mosaic and self-blur | `selection.py` |
| Defaults repeated beside `config.py` | Five differed from it | Removed. `config.py` is the only source |

Small helpers named `blur` or `smooth` still exist in several modules. They differ in how they treat borders, missing pixels or wide kernels, and joining them would change the finished pictures.

## Removed

All of it is at tag `before-unify`. Read a file with `git show before-unify:scripts/NAME.py`.

- **Trials that lost:** skyloop, spectral mix, IC 2163 palettes 06 to 12 with their depth, junction and follow versions, N159 pictures before 54, HST versions 1 to 5 and their quality checks.
- **Diagnostics whose result is recorded:** N159 tests 09 to 12, IC 2163 MIRI checks, HST boards and comparison pages.
- **Launchers for one run:** `run_f115w_stage3`, `run_miri_bands`, `run_bands` (now `main.py --attempts`).
