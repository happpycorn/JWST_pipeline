"""Flag cosmic rays per exposure group with the HAP AstroDrizzle recipe.

    python -m telescopes.hst.groups JOB.json

One process per group, because AstroDrizzle works in the current folder. A job holds
folder, inputs (name, source, sha256), instrument, camera, and optionally grid (a HAP
product that fixes the output grid) and alternate (letter of the header WCS to use).
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from astropy.io import fits

from telescopes.hst.inventory import file_hash

META = ("ROOTNAME", "DATE-OBS", "EXPTIME", "CAL_VER", "IDCTAB", "DARKFILE", "PFLTFILE")
META += ("PCTECORR", "DARKCORR", "FLATCORR")
WCS_KEYS = ("CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2", "WCSNAME")


def describe(name, sha256):
    with fits.open(name) as h:
        return {
            "name": name,
            "sha256": sha256,
            "meta": {k: h[0].header.get(k) for k in META},
            "chips": [
                {k: c.header.get(k) for k in ("WCSNAME", "PHOTFLAM", "BUNIT", "DETECTOR")}
                for c in h
                if c.name == "SCI"
            ],
        }


def alternate_wcs(name, letter):
    """Use one guide-star solution within a dither before rejecting cosmic rays."""
    with fits.open(name, mode="update") as h:
        for c in h:
            if c.name == "SCI":
                for k in WCS_KEYS:
                    c.header[k] = c.header[k + letter]


def recipe(config, rules, single, grid):
    pars = {}
    for k, v in config.items():
        if isinstance(v, dict):
            pars.update(v)
        elif k != "_mdriztab_btn_":
            pars[k] = v
    pars.update(updatewcs=False, mdriztab=False, runfile="group.log", rules_file=rules)
    if single:
        pars.update(final_bits="336", resetbits="0", skysub=False)
    if grid:
        h = fits.getheader(grid, "SCI")
        pars.update(
            final_ra=h["CRVAL1"],
            final_dec=h["CRVAL2"],
            final_crpix1=h["CRPIX1"],
            final_crpix2=h["CRPIX2"],
            final_outnx=h["NAXIS1"],
            final_outny=h["NAXIS2"],
            final_scale=abs(h["CD1_1"]) * 3600,
        )
    return pars


def run(job):
    from drizzlepac import astrodrizzle

    folder = Path(job["folder"])
    folder.mkdir(parents=True, exist_ok=False)
    os.chdir(folder)
    for row in job["inputs"]:
        shutil.copyfile(row["source"], row["name"])
        if file_hash(row["name"]) != row["sha256"]:
            raise ValueError(row["source"])
    names = [row["name"] for row in job["inputs"]]
    inputs = [describe(row["name"], row["sha256"]) for row in job["inputs"]]
    if job.get("alternate"):
        for name in names:
            alternate_wcs(name, job["alternate"])
    data = Path(astrodrizzle.__file__).parent / "pars"
    inst, cam = job["instrument"], job["camera"]
    config = data / f"hap_pars/svm_parameters/{inst}/{cam}"
    config /= f"{inst}_{cam}_astrodrizzle_any_n{len(names)}.json"
    rules = inst + "_header_hap.rules"
    pars = recipe(json.loads(config.read_text()), rules, len(names) == 1, job.get("grid"))
    shutil.copyfile(data / rules, rules)
    record = {
        "alternate": job.get("alternate"),
        "inputs": inputs,
        "params": pars,
        "recipe": config.name,
        "hash": file_hash(config),
    }
    Path("run.json").write_text(json.dumps(record, indent=2))
    astrodrizzle.AstroDrizzle(input=names, output="native_drz.fits", **pars)
    with fits.open("native_drz.fits") as h:
        if h["WHT"].data.max() <= 0:
            raise ValueError("No coverage")
    Path("done").touch()


def batch(jobs, logs):
    """Run the jobs one after another. `logs` keeps one job file and log per group."""
    logs = Path(logs)
    logs.mkdir(parents=True, exist_ok=True)
    for key, job in jobs.items():
        path = logs / (key + ".json")
        path.write_text(json.dumps(job, indent=2))
        print("group", key, flush=True)
        with (logs / (key + ".log")).open("w") as log:
            command = [sys.executable, "-m", "telescopes.hst.groups", str(path.resolve())]
            # The repository root, so that the child finds this package from any folder.
            root = Path(__file__).resolve().parents[2]
            subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    run(json.loads(Path(sys.argv[1]).read_text()))
