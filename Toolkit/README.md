# Toolkit

[Project home](../README.md) · [Experience](../Experience/README.md) · [Pipeline overview](../PIPELINE.md)

[What each module does](functions.md)

Start with the product you have. Run `jwst_env/bin/python -m Toolkit --help` to list the standalone FITS commands. The guides also cover the pipeline and target-specific recipes.

| I have | I want | Open |
|---|---|---|
| A finished target | Its picture again, or one step of it | `python -m targets` · [Projects](../Experience/Projects/README.md) |
| Object name or proposal ID | A reviewed MAST selection and calibrated exposures | [Search, download and calibrate](ingest.md) |
| Calibrated slices | One registered mosaic per filter | [Stacking](stacking.md) |
| Stripes, rectangular seams or suspicious dark regions | Evidence for which correction to try | [Background checks](stacking.md#background-checks) · [Past experiments](../Experience/Topics/background.md) |
| One finished mosaic per filter | A common WCS grid and coverage masks | [Cross-band alignment](alignment.md) |
| Bright stars, halos or diffraction spikes | Star subtraction, residual checks or a display star layer | [Stars](stars.md) · `star-model`, `subtract-stars` |
| A single band or a starless layer | A PSF and a controlled restoration trial | [Deconvolution](restoration.md) · `restore` |
| Several bands on the same grid | Continuum and feature layers | [Separation](separation.md) |
| Bands, components or separate luminance and color layers | A color composite and final image | [Color](color.md) · `rgb`, `recolor`, `screen` |

## Choosing a processing path

- **New observations.** Start with [ingest](ingest.md), inspect the [single-band mosaics](stacking.md), then [align the selected filters](alignment.md). Keep the task file, logs and manifests with the run.
- **Existing mosaics.** Check how each mosaic was made before reusing it. The alignment command reads Stage 3 products directly. A separate deconvolution output needs an explicit handoff.
- **New rendering of an old project.** Start from the earliest *changed* layer. For example, [N159 version 55](../Experience/Projects/n159/README.md) can be rendered from saved layers without repeating calibration, star subtraction or deconvolution.

Run the examples from the repository root with the [project environment](../README.md). Paths such as `<target>/<filter>` are relative to `ROOT_DIR` in [config.py](../config.py), outside the checkout. Keep the original linear data and masks separate from repaired pixels and display layers.

## FITS layer conventions

The six [standalone commands](__main__.py) use NumPy, Astropy and SciPy. The 53A/B restoration command also uses OpenCV. They do not read the active task file, change calibration or fetch data.

- Supply floating-point FITS with pixels in `SCI` or the primary image. Use 2D monochrome or channel-first RGB `(3, height, width)` on a common undistorted grid. Grid checks compare shape, FITS WCS and `ROWORDER`. Where metadata is absent, verify orientation and registration yourself.
- Each result contains float32 pixels, spatial WCS, source basenames in HISTORY and a 2D `FOOTPRINT`. A valid pixel must be finite in every layer and inside all supplied positive footprints. The rest become NaN. `MASKTYPE=VALID` cannot establish original observation coverage for repaired inputs. Preserve original masks, units, DQ, uncertainty arrays and profiles independently.
- Use a fresh output filename in an existing directory. Budget scratch space there for a second copy of the output. All commands leave the source files in place. Run `jwst_env/bin/python -m Toolkit COMMAND --help` for individual parameters.
