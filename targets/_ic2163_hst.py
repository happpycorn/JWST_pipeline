"""IC 2163 + NGC 2207, Hubble. The bands behind the adopted wallpaper.

Run with `python -m telescopes.hst ic2163`. Results used later: `uv` (F336W), `blue` (F439W),
`matched`, `wide` and `cleaned`.
"""

import json
from pathlib import Path

import numpy as np
from astropy.io import fits

from telescopes.hst import align, background, borders, cosmics, denoise, edges, halves, inventory
from telescopes.hst import combine as mosaic
from telescopes.hst import groups as exposures
from telescopes.hst import measure as layers
from telescopes.hst import project as drizzle
from telescopes.hst import psf as widths
from telescopes.hst import sky as constants
from telescopes.hst.folder import Folder
from telescopes.hst.grid import Grid

FOLDER = "IC 2163 + NGC 2207"
MANIFESTS = Path(exposures.__file__).parent / "manifests"
MANIFEST = MANIFESTS / "ic2163.csv"
# Pointing 03 of F555W uses the HAP exposures, whose WCS fits the other pointings.
HAP = {"F555W_6483_03": MANIFESTS / "ic2163_hap.csv"}
DISPLAY = "HST/WFPC2/6483/05_HAP_baseline/F555W_display_grid.fits"
SURVEY = "HST/V6_IC2163/survey"
DEEP = "HST/V9_IC2163/background"

# Where the finished run keeps each folder.
SAVED = {
    "packages": "v6/deps",
    "input": "v6/input",
    "groups": "v6/groups",
    "catalog": "v6/catalog",
    "layers": "v6/layers",
    "measure": "v6/measure",
    "fit": "v6",
    "first": "v6/a",
    "final": "v6/final",
    "psf": "v7/psf",
    "field": "v8",
    "leveled": "v8/final",
    "matched": "v9/matched205",
    "uv_parts": "v10/release",
    "uv": "v10/release/main",
    "blue_parts": "v11",
    "blue": "v11/first",
    "wide_layers": "v12/layers",
    "wide": "v12/matched205",
    "clean_layers": "v12_clean/layers",
    "cleaned": "v12_clean/matched205",
}

# Both galaxies, north turned by 21 degrees, 0.05 arcsec per pixel.
GRID = Grid(
    crval=(94.10239677372263, -21.374627666666665),
    angle=21,
    scale=0.05,
    crpix=(2520.5, 1110.5),
    shape=(2220, 5040),
)
# Wallpaper frame: a little to the lower right of the pair, turned by 8 degrees.
SHAPE = (2812, 5000)
TILT = 8.0
CENTER = (2530, 1005)
WIDE = GRID.turned(SHAPE, TILT, CENTER)
MIDDLE = (94.102397, -21.374628)
RINGS = ((150, 180), (220, 250))  # arcsec, for the levels of the survey images.
FIELD = background.Field(GRID)

INSTRUMENT = {
    "WFPC2_FLT": ("wfpc2", "pc"),
    "UVIS_FLC": ("wfc3", "uvis"),
    "HRC_FLT": ("acs", "hrc"),
}
ALTERNATE = {"F336W": "B"}  # Header WCS that agrees within each dither.
TRAILED = "17731"  # Severe tracking trails in every exposure.
ON_GAIA = "13787"  # Too little overlap with the reference, so Gaia sets its position.
NOT_ON_GAIA = ("6483", "10272")  # Too few Gaia stars.

FILTERS = {  # In the order of the fits. F435W borrows from F439W.
    "F336W": constants.Filter("uv", noise=0.18),
    "F439W": constants.Filter("vg", noise=0.105),
    "F555W": constants.Filter("gr", noise=0.045),
    "F814W": constants.Filter("iz", noise=0.04),
    "F435W": constants.Filter("vg", borrow="F439W"),
    "F625W": constants.Filter("ri", open_first=True),
    "F665N": constants.Filter("r", line=True),
}
BANDS = ("F336W", "F439W", "F555W", "F814W")
FAINT = {"F336W": 0.052, "F439W": 0.03}  # Residual scale of the second sky fit.
POINTINGS = ("6483_01", "6483_02", "6483_03")
TARGET = 4.1  # Star width in pixels.
KEEP = 0.82  # Detail threshold of the blue bands. Lower keeps more.
SHORT = {  # Stacks of few exposures, which keep cosmic rays.
    "F814W": ("F814W_16239", "F814W_13029", "F814W_13787"),
    "F555W": ("F555W_16239", "F555W_13787"),
}


def family(name):
    if "6483" in name:
        return "PC1" if name.endswith("_1") else "WF"
    return "HRC" if "10272" in name else "UVIS"


def is_pc(name):
    return family(name) == "PC1"


def group_rows():
    found = {}
    for row in inventory.rows(MANIFEST):
        if row["group"].endswith("DRZ"):
            continue
        name = Path(row["path"]).name
        visit = "_" + name[4:6] if name.startswith("u") else ""
        found.setdefault(f"{row['filter']}_{row['proposal']}{visit}", []).append(row)
    return found


def registered_by(key):
    return "gaia" if ON_GAIA in key else "registration"


def load(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def plane(path, name=0):
    return fits.getdata(path, name).astype("f4")


def check(p):
    """Compare size and digest of the 85 downloaded files with the manifest."""
    for manifest in (MANIFEST, *HAP.values()):
        print(manifest.name, len(list(inventory.check(p.data, manifest, hashes=True))))


def stage(p):
    """Copy the inputs, because AstroDrizzle writes flags into them."""
    inventory.copy(p.data, MANIFEST, p.at("input").places[0])


def groups(p, *keys):
    """Flag cosmic rays in each exposure group. 9 GB."""
    source = p.at("input")
    jobs = {}
    for key, rows in group_rows().items():
        if (keys and key not in keys) or (p.at("groups") / f"{key}/done").exists():
            continue
        paths = [(source / Path(r["path"]).name, r["sha256"]) for r in rows]
        if key in HAP:
            hap = {r["path"][-17:-9]: r for r in inventory.rows(HAP[key])}
            hap = [hap[path.name[:8]] for path, _ in paths]
            paths = [(p.data / r["path"], r["sha256"]) for r in hap]
        instrument, camera = INSTRUMENT[rows[0]["group"]]
        jobs[key] = {
            "folder": str(p.at("groups").new(key)),
            "inputs": [{"name": q.name, "source": str(q), "sha256": h} for q, h in paths],
            "instrument": instrument,
            "camera": camera,
            "alternate": ALTERNATE.get(key[:5]),
        }
        if instrument == "wfpc2":
            pattern = f"hst_6483_{key[-2:]}_wfpc2_pc_{key[:5].lower()}*drz.fits"
            (product,) = source.glob(pattern)
            jobs[key]["grid"] = str(product)
    exposures.batch(jobs, p.at("group_logs").places[0])


def positions(p, *keys):
    """Shift, turn and scale of each group against the F555W mosaic, or Gaia."""
    catalogs, folder = p.at("catalog"), p.at("groups")
    if not (catalogs / "ref.npy").exists():
        ref = align.catalog(p.data / DISPLAY, GRID, mask="FOOTPRINT")
        np.save(catalogs.new("ref.npy"), ref)
    ref = np.load(catalogs / "ref.npy")
    for key in keys or group_rows():
        print(key, *align.summary(align.group(folder, catalogs, key, ref, GRID)), flush=True)
        if not any(part in key for part in NOT_ON_GAIA):
            table = p.data / SURVEY / "gaia_wide.csv"
            info = align.gaia(folder, catalogs, key, table, GRID)
            print("  gaia", *align.summary(info), flush=True)


def project(p, *keys):
    """Drizzle every chip onto the grid of the pair."""
    for key in keys or [k for k in group_rows() if TRAILED not in k]:
        done = drizzle.group(p.at("groups"), key, GRID, p.at("layers"), registered_by(key))
        save(p.at("groups").new(f"{key}/projected.json"), done)


def measure(p):
    """Star widths and sky tiles of each layer, and the survey light in the same tiles."""
    fields = layers.survey(p.data / SURVEY, "uvgriz", GRID, MIDDLE, RINGS)
    np.savez(p.at("fit").new("sky.npz"), **fields)
    for path in p.at("layers").glob("*.fits"):
        sky, tiles, stars = layers.measure(path, GRID.shape)
        out = p.at("measure").new(path.stem + ".npz")
        np.savez(out, sky=sky, tiles=tiles, stars=np.array(stars))


def sky(p):
    """One continuum relation per filter and one constant per layer."""
    survey = np.load(p.at("fit") / "sky.npz")
    regions = constants.mask(p.data / SURVEY / "gaia_wide.csv", GRID)
    record = {}
    for band, setup in FILTERS.items():
        record[band] = constants.fit(p.at("measure"), band, setup, survey, regions, record)
    save(p.at("fit").new("background.json"), record)


def stack(p, name, bands, rims=None):
    record = load(p.at("fit") / "background.json")
    est = mosaic.reference(p.at("measure"), family)
    target = max(TARGET, np.ceil(max(w for w, _ in est.values()) * 10) / 10)
    for band in bands:
        path = p.at(name).new(band + ".fits")
        args = GRID, band, record[band], est, target, family, rims
        mosaic.combine(path, p.at("layers"), *args)


def first(p, *bands):
    """Mosaics without rim correction, to measure the rims."""
    stack(p, "first", bands or FILTERS)


def rims(p):
    """Light missing along the borders of the WFPC2 chips."""
    report = {}
    for band in ("F439W", "F555W", "F814W", "F336W"):
        rows = mosaic.layer_rows(p.at("first") / (band + ".fits"))
        for camera in ("PC1", "WF"):
            args = p.at("layers"), rows, GRID.shape, POINTINGS, camera, family
            report[f"{band}_{camera}"] = edges.measure(*args)
    save(p.at("fit").new("edges.json"), report)


def final(p, *bands):
    """Mosaics with rim correction."""
    stack(p, "final", bands or FILTERS, load(p.at("fit") / "edges.json"))


def psf(p, *bands):
    """Widths of the same stars in different cameras."""
    ref = np.load(p.at("catalog") / "ref.npy")
    for band in bands or BANDS:
        rows = mosaic.layer_rows(p.at("final") / (band + ".fits"))
        pairs = widths.pairs(p.at("layers"), rows, ref, family)
        save(p.at("psf").new(band + ".json"), {"pairs": pairs})
        print(band, {k: len(v) for k, v in pairs.items()}, flush=True)


def levels(p):
    """Second sky constants of F336W and F439W, from a wider field and UV light."""
    out = p.at("field")
    fields, info = background.survey(
        p.data / DEEP / "survey", p.data / SURVEY / "gaia_wide.csv", FIELD
    )
    np.savez_compressed(out.new("reference.npz"), **fields)
    save(out.new("reference.json"), info)
    light = background.templates(fields, p.data / DEEP / "NUV_all.fits", FIELD)
    record = load(p.at("fit") / "background.json")
    result = {}
    for band, scale in FAINT.items():
        tiles = {}
        for key in (k for k in group_rows() if k.startswith(band)):
            tiles |= background.wide_tiles(p.at("groups"), key, FIELD, p.at("measure"))
        np.savez_compressed(out.new(band + "_wide.npz"), **tiles)
        args = p.at("measure"), tiles, record[band], light, FIELD, scale
        result[band] = background.fit(*args)
    save(out.new("adjust.json"), result)


def calibration(p, band):
    """Final sky constants, star widths and rims of one filter.

    F336W keeps the widths as measured, the choice behind its adopted version."""
    record = load(p.at("fit") / "background.json")[band]
    extra = load(p.at("field") / "adjust.json").get(band)
    if extra:
        assert extra["names"] == record["names"]
        total = np.array(record["subtract"]) + extra["extra_subtract"]
        record["subtract"] = total.tolist()
    est = mosaic.reference(p.at("measure"), family)
    if band != "F336W":
        pairs = load(p.at("psf") / (band + ".json"))["pairs"]
        widths.adjust(est, band, widths.calibrate(pairs), family)
    return record, est, load(p.at("fit") / "edges.json")


def matched_place(p, band):
    """The finished run keeps F336W apart from the other bands."""
    if band != "F336W":
        return p.at("matched")
    return Folder(p.at("matched").places[0], *p.at("leveled").places)


def matched(p, *bands):
    """Mosaics at one resolution of 0.205 arcsec with the final constants."""
    for band in bands or BANDS:
        record, est, rim = calibration(p, band)
        path = p.at("matched").new(band + ".fits")
        args = GRID, band, record, est, TARGET, family, rim
        mosaic.combine(path, p.at("layers"), *args, notes=("Second sky constants.",))


def open_band(p, band):
    path = matched_place(p, band) / (band + ".fits")
    a, head = fits.getdata(path, "SCI", header=True)
    w = plane(path, "WHT")
    rows = mosaic.layer_rows(path)
    pc = borders.share(p.at("layers"), rows, w, is_pc)
    return a.astype("f4"), w, rows, pc, head


def half_noise(p, name, rows, w):
    """Noise image of a band. It takes minutes, so it is kept."""
    out = p.at(name)
    if not (out / "half_difference.fits").exists():
        d = halves.half_difference(p.at("groups"), p.at("layers"), rows, w, GRID)
        fits.writeto(out.new("half_difference.fits"), d, checksum=True)
    return plane(out / "half_difference.fits")


def write_display(path, a, head, *notes):
    head = head.copy()
    head.remove("PSFTARG", ignore_missing=True)
    head["DENOISE"] = (KEEP, "Relative detail selection threshold")
    head["EXTNAME"] = "DISPLAY"
    for note in ("Display only, not for photometry. No other band blended.", *notes):
        head["HISTORY"] = note
    fits.writeto(path, a, head, checksum=True, overwrite=True)


def uv(p):
    """F336W for display: weak samples put back, PC1 borders repaired, denoised."""
    a, w, rows, pc, head = open_band(p, "F336W")
    parts = p.at("uv_parts")
    if not (parts / "relaxed.fits").exists():
        args = p.at("groups"), p.at("input"), p.at("layers"), rows, a, w, GRID, is_pc
        trial, log = halves.relax(*args)
        fits.writeto(parts.new("relaxed.fits"), trial, checksum=True)
        save(parts.new("relaxed.json"), log)
    trial = plane(parts / "relaxed.fits")
    d = half_noise(p, "uv_parts", rows, w)
    strips = list(borders.slices(pc))
    fixed, shifts = halves.recenter(p.at("layers"), rows, a, w, trial, is_pc)
    fixed = fixed + borders.correction(fixed, pc, strips)
    out = denoise.reduce(fixed, d, pc, w, KEEP)
    notes = "Weak rejected PC1 samples restored.", "PC1 border correction."
    write_display(p.at("uv").new("F336W_display.fits"), out, head, *notes)
    quality = {k: borders.evaluate(z, pc, strips) for k, z in (("before", a), ("after", out))}
    save(p.at("uv").new("metrics.json"), {"recenter": shifts, **quality})


def blue(p):
    """F439W for display: PC1 borders repaired, denoised, broad light kept."""
    a, w, rows, pc, head = open_band(p, "F439W")
    reference = mosaic.layer_rows(matched_place(p, "F336W") / "F336W.fits")
    scale = denoise.wf_noise(rows, is_pc) / denoise.wf_noise(reference, is_pc)
    d = half_noise(p, "blue_parts", rows, w)
    strips = list(borders.slices(pc))
    fixed = a + borders.correction(a, pc, strips)
    out = denoise.scaled(fixed, d, pc, w, scale, KEEP).astype("f4")
    out = denoise.compensate(fixed, out, w)
    notes = "PC1 border correction.", "Broad light restored after denoising."
    write_display(p.at("blue").new("F439W_blue.fits"), out, head, *notes)
    quality = {k: borders.evaluate(z, pc, strips) for k, z in (("before", a), ("after", out))}
    save(p.at("blue").new("metrics.json"), {"scale": scale, **quality})


def wide_layers(p, *keys):
    """Drizzle the four broad bands onto the wallpaper frame."""
    known = [k for k in group_rows() if k[:5] in BANDS and TRAILED not in k]
    for key in keys or known:
        drizzle.group(p.at("groups"), key, WIDE, p.at("wide_layers"), registered_by(key))


def wide_mosaic(p, source, name, bands):
    for band in bands:
        record, est, rim = calibration(p, band)
        record, report = mosaic.adopt(source, band, record, est, WIDE.shape, family)
        path = p.at(name).new(band + ".fits")
        mosaic.combine(path, source, WIDE, band, record, est, TARGET, family, rim)
        save(p.at(name).new(band + "_layers.json"), report)


def wide(p, *bands):
    """Mosaics on the wallpaper frame. F336W and F439W are used from here."""
    wide_mosaic(p, p.at("wide_layers"), "wide", bands or BANDS)


def cleaned(p, *bands):
    """F814W and F555W without the cosmic rays of the short stacks. F814W goes first."""
    source = Folder(*p.at("clean_layers").places, *p.at("wide_layers").places)
    for band in bands or SHORT:
        data = []
        for key in SHORT[band]:
            data += cosmics.exposures(p.at("groups"), key, WIDE, registered_by(key))
        red = plane(p.at("cleaned") / "F814W.fits", "SCI") if band == "F555W" else None
        # The two F555W exposures of 13787 share one pointing, so hot pixels repeat.
        before = p.at("wide_layers")
        report = cosmics.clean(data, before, source, red, repeated=(ON_GAIA,))
        save(p.at("cleaned").new(band + "_clean.json"), report)
        del data
        wide_mosaic(p, source, "cleaned", [band])


STEPS = (
    check,
    stage,
    groups,
    positions,
    project,
    measure,
    sky,
    first,
    rims,
    final,
    psf,
    levels,
    matched,
    uv,
    blue,
    wide_layers,
    wide,
    cleaned,
)
