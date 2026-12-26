# astro-pipeline

Build mosaics from JWST and Hubble exposures, diagnose uneven backgrounds, and turn registered bands into layered color images. Other telescopes can be added. Start with the inputs you already have.

| [Toolkit · 做圖](Toolkit/README.md) | [Experience · 查經驗](Experience/README.md) |
|---|---|
| [Find exposures and calibrate](Toolkit/ingest.md) | [Which targets and products exist?](Experience/Projects/README.md) |
| [Stack one filter and check the background](Toolkit/stacking.md) | [Why are there stripes, seams or missing clouds?](Experience/Topics/background.md) |
| [Align filters and preserve coverage](Toolkit/alignment.md) | [How did L483 reveal over-subtraction?](Experience/Topics/background.md#destriping-trials-on-l483) |
| [Build and subtract a star model](Toolkit/stars.md) | [Where did the stellar halos come from?](Experience/Topics/stars.md) |
| [Run a deconvolution trial](Toolkit/restoration.md) | [How did the N159 restoration branches differ?](Experience/Topics/restoration.md) |
| [Separate continuum and features](Toolkit/separation.md) | [Which spectral models were used?](Experience/Topics/color.md) |
| [Assemble RGB, transfer luminance and add stars](Toolkit/color.md) | [How can I reproduce N159 version 55?](Experience/Projects/n159/README.md) |

[中文操作手冊](PIPELINE.md) · [N159 成品與重建](Experience/Projects/n159/README.md) · [原始實驗筆記](NOTES.md)

## Run locally

From the repository root on WSL/Linux with Python 3.12, create the main environment. Rendering star fields also needs g++ with OpenMP.

```bash
python3.12 -m venv jwst_env
jwst_env/bin/python -m pip install -r requirements-jwst.txt
jwst_env/bin/python -m Toolkit --help
PYTHONDONTWRITEBYTECODE=1 jwst_env/bin/python -m unittest discover -s tests -v
PYTHONDONTWRITEBYTECODE=1 hst_env/bin/python -m unittest discover -s tests/hst   # Hubble
```

Of the six standalone [FITS operations](Toolkit/README.md#fits-layer-conventions), five use only NumPy, SciPy and Astropy. The per-band `restore` command also needs OpenCV. Tests use synthetic inputs. To generate theoretical PSFs, create a separate environment for STPSF's NumPy requirement and set `STPSF_PATH` to its reference directory. See Stage 7 in [the log](NOTES.md).

```bash
python3.12 -m venv stpsf_env
stpsf_env/bin/python -m pip install -r requirements-stpsf.txt
```

Hubble runs in a third environment, [requirements-hst.txt](requirements-hst.txt), because DrizzlePac pins its versions. See [the setup](Experience/Projects/ic2163-ngc2207/hst/README.md#重跑).

Personal/backyard camera stacking (macOS + Siril CLI) needs only NumPy, [requirements-backyard.txt](requirements-backyard.txt):

```bash
python -m telescopes.backyard test
```

## Before processing observations

1. Check the data paths in [config.py](config.py), CRDS and scratch paths in [settings.py](telescopes/jwst/settings.py), and exposure rules of the target in `targets/` ([format](telescopes/jwst/selection.py)). The checkout has local WSL defaults. Follow [ingest](Toolkit/ingest.md) to generate and review a separate task file. Scout enables all rows. Explicit filters can override disabled rows.
2. `python -m telescopes.jwst run` skips existing final mosaics. Deconvolution and cross-band alignment are off by default. `--resume-postprocess` can modify existing slices in place. Check the per-band results in `_run_manifests/` and preserve the task file and `alignment_manifest.json`.
3. Inspect both detector-row residuals and tile offsets. A consistent [background fit](Experience/Topics/background.md) can still remove real emission in a crowded field. Keep pre-repair coverage, signed working layers and independent exposure checks. Use calibrated exposures with uncertainties for photometry and line measurements.

## Repository and data

[Toolkit](Toolkit/README.md) contains operational guides and independent FITS commands. [Experience](Experience/README.md) indexes decisions, measurements and project recipes. The code has four parts, and [the function list](Toolkit/functions.md) maps every operation to its module.

| Folder | Holds | Run |
|---|---|---|
| [Toolkit](Toolkit/) | Operations for any telescope: common grid, PSF, stars, separation, restoration, tone, color, export | `python -m Toolkit --help` |
| [telescopes/jwst](telescopes/jwst/) | JWST download, calibration, stacking and alignment | `python -m telescopes.jwst run`, `python -m telescopes.jwst --help` |
| [telescopes/hst](telescopes/hst/) | Hubble cosmic rays, registration, drizzle, sky and mosaics | `hst_env/bin/python -m telescopes.hst ic2163` |
| [telescopes/backyard](telescopes/backyard/) | Personal/backyard camera ingest, checks and Siril CLI stacking | `python -m telescopes.backyard --help` |
| [targets](targets/) | Values and step list of each finished picture | `python -m targets` |

A new telescope gets its own folder under `telescopes/` for download and calibration. Everything after the calibrated mosaic is shared. The programs from before the merge are at tag `before-unify`.

Git stores code, documentation, tests and selected small reports. Observations, local task selections, CRDS/STPSF data, work layers, finished images and some project recipes live outside Git. See the [project inventory](Experience/Projects/README.md) before attempting a replay.
