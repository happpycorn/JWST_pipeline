# Working on this JWST project

- Begin with [Toolkit](Toolkit/README.md) for running a step or [Experience](Experience/README.md) for a symptom. The [project inventory](Experience/Projects/README.md) maps saved layers to target-specific workflows. English summaries link to the original Chinese records.
- Check the live configuration, task selection, input inventory and run manifests before interpreting old experiments. [NOTES.md](NOTES.md) includes superseded settings and historical TODOs. For N159, [the version 55 guide](N159.md) describes the adopted replay.
- Background issues span detector rows, overlap offsets and coverage. Use [the evidence guide](Experience/Topics/background.md) to distinguish them before changing defaults. Compare the same crop and stretch. Preserve signed pixels and the original observed footprint.
- Where data goes, for every telescope, is defined in `/mnt/d/Astronomy/00_LAYOUT.md`: target first, then source. Active targets stay under `ROOT_DIR` on C. Finished ones move to `/mnt/d/Astronomy` without leaving links behind; update the paths that code still uses. Trials go in `~/scratch/<target>`.
- Source lives in `core/`, `scripts/`, `tools/`, `n159/` and `Toolkit/`. Observation files and archived recipes use external paths. Keep new trials in separate outputs so reference layers remain reproducible.
- Run `PYTHONDONTWRITEBYTECODE=1 jwst_env/bin/python -m unittest discover -s tests -v` from the repository root. See [setup](README.md#run-locally) for dependencies. Document reusable commands in Toolkit and target-specific findings in Experience.
