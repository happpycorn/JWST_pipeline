# JWST imaging pipeline

Build NIRCam and MIRI mosaics, diagnose uneven backgrounds, and turn registered bands into layered color images. Start with the inputs you already have.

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

From the repository root on WSL/Linux with Python 3.12, create the main environment. The second requirements file below adds the N159 renderer and test dependencies. Rendering also needs g++ with OpenMP.

```bash
python3.12 -m venv jwst_env
jwst_env/bin/python -m pip install -r requirements-jwst.txt -r n159/requirements.txt
jwst_env/bin/python -m Toolkit --help
PYTHONDONTWRITEBYTECODE=1 jwst_env/bin/python -m unittest discover -s tests -v
```

Of the six standalone [FITS operations](Toolkit/README.md#fits-layer-conventions), five use only NumPy, SciPy and Astropy. The per-band `restore` command also needs OpenCV from `n159/requirements.txt`. Tests use synthetic inputs. To generate theoretical PSFs, create a separate environment for STPSF's NumPy requirement and set `STPSF_PATH` to its reference directory. See Stage 7 in [the log](NOTES.md).

```bash
python3.12 -m venv stpsf_env
stpsf_env/bin/python -m pip install -r requirements-stpsf.txt
```

## Before processing observations

1. Check data, CRDS and scratch paths plus target-specific exclusions in [config.py](config.py). The checkout has local WSL defaults. Follow [ingest](Toolkit/ingest.md) to generate and review a separate task file. Scout enables all rows. Explicit filters can override disabled rows.
2. [main.py](main.py) skips existing final mosaics. Deconvolution and cross-band alignment are off by default. `--resume-postprocess` can modify existing slices in place. Check the per-band results in `_run_manifests/` and preserve the task file and `alignment_manifest.json`.
3. Inspect both detector-row residuals and tile offsets. A consistent [background fit](Experience/Topics/background.md) can still remove real emission in a crowded field. Keep pre-repair coverage, signed working layers and independent exposure checks. Use calibrated exposures with uncertainties for photometry and line measurements.

## Repository and data

[Toolkit](Toolkit/README.md) contains operational guides and independent FITS commands. [Experience](Experience/README.md) indexes decisions, measurements and project recipes. Existing imports and launch paths stay in [core](core/), [scripts](scripts/), [tools](tools/) and [n159](n159/).

Git stores code, documentation, tests and selected small reports. Observations, local task selections, CRDS/STPSF data, work layers, finished images and some project recipes live outside Git. See the [project inventory](Experience/Projects/README.md) before attempting a replay.
