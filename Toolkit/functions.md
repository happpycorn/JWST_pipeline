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
| Color operations | [color.py](color.py) | sRGB curves, luminance transfer, Screen, `nb_blend` (linear NB-RGB, NaN/footprint-safe), palettes |
| Stars over the picture, crop, export | [finish.py](finish.py), [export.py](export.py) | |
| C++ kernels | [native.py](native.py), [cpp](cpp/) | Compiled on first use, cached outside the repository |

## JWST: `python -m telescopes.jwst`

| Job | Module |
|---|---|
| Search MAST and write a task file | [scout.py](../telescopes/jwst/scout.py) |
| Which exposures belong to a band, and to a target | [optics.py](../telescopes/jwst/optics.py), [selection.py](../telescopes/jwst/selection.py) |
| Download, stages 1 and 2 | [downloader.py](../telescopes/jwst/downloader.py), [pipeline12.py](../telescopes/jwst/pipeline12.py) |
| Exposure levels, mosaic | [graph_bg_matcher.py](../telescopes/jwst/graph_bg_matcher.py), [mosaic.py](../telescopes/jwst/mosaic.py), [background_check.py](../telescopes/jwst/background_check.py) |
| Row and column stripes | [destripe_selfblur.py](../telescopes/jwst/destripe_selfblur.py), [miri_selfblur.py](../telescopes/jwst/miri_selfblur.py) |
| Pattern fixed to the MIRI detector | [detector_sky.py](../telescopes/jwst/detector_sky.py) |
| Bands onto one canvas | [alignment.py](../telescopes/jwst/alignment.py) |
| Richardson–Lucy, PCA, blind NMF | [deconv.py](../telescopes/jwst/deconv.py), [pca.py](../telescopes/jwst/pca.py), [nmf.py](../telescopes/jwst/nmf.py) |

## Hubble: `python -m telescopes.hst`, with `hst_env`

| Job | Module |
|---|---|
| Check the downloaded files | [inventory.py](../telescopes/hst/inventory.py) |
| Cosmic rays per exposure group, and in short stacks | [groups.py](../telescopes/hst/groups.py), [cosmics.py](../telescopes/hst/cosmics.py) |
| Position of each group | [align.py](../telescopes/hst/align.py) |
| Drizzle single chips onto the final grid | [grid.py](../telescopes/hst/grid.py), [project.py](../telescopes/hst/project.py) |
| Star widths, sky tiles, sky constants | [measure.py](../telescopes/hst/measure.py), [psf.py](../telescopes/hst/psf.py), [sky.py](../telescopes/hst/sky.py), [background.py](../telescopes/hst/background.py) |
| Mosaic of several cameras | [combine.py](../telescopes/hst/combine.py), [edges.py](../telescopes/hst/edges.py), [borders.py](../telescopes/hst/borders.py) |
| Independent halves, noise, denoising | [halves.py](../telescopes/hst/halves.py), [denoise.py](../telescopes/hst/denoise.py) |

## How the versions were merged on 2026-12-26

The old code had 1,114 functions in about 28,000 lines, spread over two repositories. Names repeated across files covered 527 of them, and 43 were near copies. The new code has 768 functions in about 17,300 lines.

| Operation | Versions found | Kept |
|---|---|---|
| Star renderer | N159 `n159/`, four older N159 scripts, L483 copy | One, with angles, palette and levels as parameters |
| Spectral fit | `run_nmf` helpers, N159, L483 and NGC 5134 copies | `unmix.py`. The zero and coverage rules that differed became options |
| PSF stamp | `make_psf.py`, L483 `psf.py` | `stpsf_models.py`, always filter before detector |
| Seam correction | N159 and L483 | `seams.py` |
| Restoration | 53A/B in Toolkit, L483 trust version | `restoration.py` |
| Tone | N159 recipes 51B and 53D, L483 `tone` | `tone.py`. IC 2163 stays apart, because it must not lift contrast of faint grain |
| Exposure selection | Three filters in the downloader, mosaic and self-blur | `selection.py` |
| Defaults repeated beside `config.py` | Five differed from it | Removed. `config.py` holds the shared values and `telescopes/jwst/settings.py` the JWST ones |

Small helpers named `blur` or `smooth` still exist in several modules. They differ in how they treat borders, missing pixels or wide kernels, and joining them would change the finished pictures.

## Removed

All of it is at tag `before-unify`. Read a file with `git show before-unify:scripts/NAME.py`.

- **Trials that lost:** skyloop, spectral mix, IC 2163 palettes 06 to 12 with their depth, junction and follow versions, N159 pictures before 54, HST versions 1 to 5 and their quality checks.
- **Diagnostics whose result is recorded:** N159 tests 09 to 12, IC 2163 MIRI checks, HST boards and comparison pages.
- **Launchers for one run:** `run_f115w_stage3`, `run_miri_bands`, `run_bands` (now `run --attempts`).
