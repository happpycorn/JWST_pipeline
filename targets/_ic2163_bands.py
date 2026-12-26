"""IC 2163 + NGC 2207: from calibrated mosaics to the starless bands of the picture.

Every step reads the output of the earlier ones from the work folder. What is not there yet
comes from the finished products of the target folder, so any step can start alone.
"""

import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

import config
from Toolkit import chipsky, deconvolve, denoise, groups, matched, repair, starlayer
from Toolkit.starcheck import align, catalog, read
from Toolkit.starcheck import stars as measure_stars

# Mosaics, exposure groups and records written by the HST workflow.
HST_OUTPUTS = Path(os.environ.get("HST_OUTPUTS", Path.home() / "HST/outputs"))
GAIA = "HST/V6_IC2163/survey/gaia_wide.csv"
OFFICIAL = "00_MAST/JWST_6553_I2D/jw06553-o001_t001_miri_{}_i2d.fits"
STAGE3 = "02_miri_local_v2/{0}/04_stage3/MIRI_local_v2_{0}_final_i2d.fits"

HST = ("F555W", "F814W")
BLUE = ("F439W", "F336W")
MIRI = ("F770W", "F1130W", "F1500W")

# Finished products by step name.
SAVED = {
    "columns": "03_miri_columns_v3",
    "plane": "04_miri_flat_v4",
    "flat": "05_miri_flat_v5",
    "miri": "Work/MIRI_v5_mended",
    "blue": "Work/HST_blue_v2",
    "quiet": "Work/HST_v12_graxpert",
    "defects": "Work/repair_edges/masks",
    "sharp": "Work/MIRI_deconv_v3",
    "stars": "Work/stars/after_edges",
    "starless": "Work/v13_inputs/hst_starless",
    "profiles": "Work/HST_deconv/psf",
    "restored": "Work/HST_deconv_starless",
}
REPAIRED = {b: f"Work/repair_edges/HST_v12_graxpert/{b}.fits" for b in HST}
REPAIRED |= {b: f"Work/repair_edges/HST_blue_v2/{b}.fits" for b in BLUE}
REPAIRED |= {b: f"Work/repair_edges/MIRI_v5_mended/{b}.fits" for b in MIRI}

# --- MIRI background, on the grid of the official F770W mosaic ---

GRID = (2090, 2984)
WINDOW = np.s_[139:1950, 481:2810]  # Part of that grid with full coverage
MIDDLE = 1109.5  # Row of the V9 HST mosaic, 0.05 arcsec, between the two sky regions
SIDE = 85  # Blank sky starts this far from it, arcsec
# Generous outline of both galaxies, the outer arms and the companion on the right edge.
GALAXY = [
    [690, 2090], [720, 1700], [760, 1400], [800, 1290], [760, 1100],
    [800, 1000], [850, 900], [880, 560], [1080, 380], [1280, 100],
    [1700, 60], [2300, 60], [2600, 150], [2760, 330], [2984, 380],
    [2984, 1060], [2560, 1130], [2480, 1300], [2350, 1460], [1700, 1640],
    [1300, 1900], [1150, 2090],
]  # fmt: skip

# --- picture frame: 5000 x 2812 pixels, turned by 8 degrees ---

PIX = 0.05  # arcsec
SHAPE = (2812, 5000)
TILT, CENTER = 8.0, (2530.0, 1005.0)  # Same as in the HST workflow.
CHIPS = tuple(f"{p}_{c}" for p in ("01", "02", "03") for c in (2, 3, 4))
TILTED = "01_4"  # The only WFPC2 chip whose sky gradient the overlaps support.

STAR_GROUP = np.s_[430:870, 0:500]  # Bright stars, owned by the star repair.
# Spikes of stars outside the frame: start, end, affected group, comparison group, box.
SPIKES = {
    "F555W": "F555W_16239_1 F555W_6483_03_3",
    "F814W": "F814W_16239_1 F814W_6483_03_3",
}
SPIKES = {
    b: [((4560, 1633), (4999, 1480), *names.split(), np.s_[1440:1660, 4540:5000])]
    for b, names in SPIKES.items()
}
# Blue border in pixels: ignored below, full weight above. F336W is too bright over 50 px.
RIM = {"F439W": (6, 26), "F336W": (10, 50)}

# --- MIRI deconvolution ---

PUPIL_ANGLE = -16.0  # The V3 axis lies 16 degrees from the frame's up direction.
PIXELS = ((20.84, 0.111), (29.0, 0.111))  # Detector and mosaic pixels: angle, side
# Gaia stars on this frame (x, y), clear of galaxy light and of filled cores.
TRAIN = [(4368, 2180), (2774, 466), (282, 609), (4867, 1102), (792, 1461), (2045, 2732)]
CHECK = [(263, 695), (3497, 426), (1120, 1065), (607, 1648), (321, 503), (895, 531)]
# Only F770W is sharpened. The components need the PSF of all three bands.
SHARP = {"F770W": {"steps": 3, "inner": 8, "outer": 12, "level": 6.0}}


def have(p, step, name):
    """Output file of a step: from this run, else from the finished products."""
    own = p.work / step / name
    return own if own.exists() else p.data / SAVED[step] / name


def repaired_path(p, band):
    own = p.work / "repaired" / f"{band}.fits"
    return own if own.exists() else p.data / REPAIRED[band]


def masks(p, band):
    """Folder that holds the repair of a band."""
    return have(p, "defects", f"{band}.fits").parent


def official(p, band):
    return p.data / OFFICIAL.format(band.lower())


def mosaic(band):
    """HST mosaic on the picture frame. F555W and F814W come without cosmic-ray scars."""
    folder = "v12_clean" if band in HST else "v12"
    return HST_OUTPUTS / folder / "matched205" / f"{band}.fits"


def original(band):
    with fits.open(mosaic(band)) as h:
        return h["SCI"].data.astype("f4"), h["WHT"].data.astype("f4")


def grid_wcs(p):
    return WCS(fits.getheader(official(p, MIRI[0]), "SCI"), naxis=2)


def out_folder(p, step):
    cv2.setNumThreads(3)
    dest = p.work / step
    dest.mkdir(parents=True, exist_ok=True)
    return dest


def columns(p):
    """MIRI: offsets of the detector columns. Needs the aligned exposures of stage 3."""
    from telescopes.jwst import detector_sky as sky

    dest = out_folder(p, "columns")
    for b in MIRI:
        band = sky.Band.read(p.data / STAGE3.format(b))
        table = sky.columns(band)
        (dest / f"{b}_offsets.json").write_text(json.dumps(table))
        sky.correct_columns(band, table, dest / f"{b}_columns.fits")
        print(b, "columns", flush=True)


def plane(p):
    """MIRI: a plane through the outer sky, only used to find stars and blank sky."""
    from telescopes.jwst import detector_sky as sky

    dest, ref = out_folder(p, "plane"), grid_wcs(p)
    cat = catalog(p.data / GAIA)
    frame = WCS(fits.getheader(p.data / "HST/V9_IC2163/recommended205/F555W.fits", "SCI"))
    _, row = sky.mapping(ref, frame, *(slice(0, n) for n in GRID))
    side = (row - MIDDLE) * PIX
    seen = np.zeros(GRID, bool)
    seen[WINDOW] = True
    maps = []
    for b in MIRI:
        band = sky.Band.read(p.data / STAGE3.format(b))
        maps.append(sky.project(band.mosaic, ref, GRID))
        seen &= np.isfinite(sky.project(official(p, b), ref, GRID))
        seen &= sky.exposure_count(band, ref, GRID) >= 3
    blank = sky.outer_sky(maps, seen, ref.world_to_pixel_values(cat["ra"], cat["dec"]), side, SIDE)
    blank &= abs(side) > SIDE
    fits.writeto(dest / "sky_mask.fits", blank.astype("u1"), ref.to_header(), overwrite=True)
    for b in MIRI:
        level_plane(p, b, blank, side, ref, dest)


def level_plane(p, b, blank, side, ref, dest):
    from telescopes.jwst import detector_sky as sky

    source = have(p, "columns", f"{b}_columns.fits")
    fit = sky.fit_plane(sky.cells(sky.project(source, ref, GRID), blank, side))
    sky.subtract_plane(source, dest / f"{b}_flat.fits", fit, ref)
    print(b, "plane", np.round(fit, 4), flush=True)
    return fit


def flat(p):
    """MIRI: a pattern fixed to the detector and one level per exposure."""
    from telescopes.jwst import detector_sky as sky

    dest, ref, report = out_folder(p, "flat"), grid_wcs(p), {}
    blank = sky.blank_sky([have(p, "plane", f"{b}_flat.fits") for b in MIRI], ref, GRID, GALAXY)
    for b in MIRI:
        band = sky.Band.read(p.data / STAGE3.format(b))
        offsets = json.loads(have(p, "columns", f"{b}_offsets.json").read_text())
        pattern, level, n = sky.fit(*sky.table(band, offsets, ref, blank), blank, band.visit)
        paths = have(p, "columns", f"{b}_columns.fits"), dest / f"{b}_flat.fits"
        report[b] = {
            "replay_p50_p95_p999": sky.correct_pattern(band, pattern, level, *paths),
            "bins_with_two_training_visits": (n >= 2).mean((1, 2)).tolist(),
            "exposure_levels": level.tolist(),
        }
        print(b, "pattern", flush=True)
    (dest / "results.json").write_text(json.dumps(report, indent=2))


def miri(p):
    """MIRI: onto the picture frame, tied to F555W by Gaia stars. Rejected cores refilled."""
    dest = out_folder(p, "miri")
    base, ref, _ = read(HST_OUTPUTS / "v12/matched205/F555W.fits")
    cat = catalog(p.data / GAIA)
    found, info = {"F555W": measure_stars(base, ref, cat, ref)}, {}
    del base
    for b in MIRI:
        a, w, _ = read(have(p, "flat", f"{b}_flat.fits"))
        found[b] = measure_stars(a, w, cat, ref)
        shift = align(found, b, "F555W", "F770W")
        a = repair.resample(a, w, ref, SHAPE, shift)
        other, w, _ = read(official(p, b))
        other = repair.resample(other, w, ref, SHAPE, shift)
        a, marker, rows = repair.fill(a, other)
        repair.finish_cores(a, marker, rows)
        seen = np.isfinite(a)
        a, changed = repair.mend(a, marker, other)
        head = ref.to_header()
        head["BUNIT"], head["FILTER"], head["BGTYPE"] = "MJy/sr", b, "DETPAT"
        head["HISTORY"] = f"Enclosed gaps and dimmed rims taken from {official(p, b).name}"
        planes = {"FOOTPRINT": seen, "FILLED": marker, "MENDED": changed}
        extra = [fits.ImageHDU(z.astype("u1"), name=name) for name, z in planes.items()]
        hdus = fits.HDUList([fits.PrimaryHDU(a, head), *extra])
        hdus.writeto(dest / f"{b}.fits", checksum=True, overwrite=True)
        info[b] = {"shift_px": shift.tolist(), "filled": rows}
        print(b, "shift", np.round(shift, 3), "gaps", len(rows), flush=True)
    (dest / "wide.json").write_text(json.dumps(info, indent=2))


def chip_layout(band):
    t = np.radians(TILT)
    turn = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    offset = (np.array(SHAPE[::-1]) - 1) / 2 - turn @ np.array(CENTER)
    rows = json.loads((HST_OUTPUTS / f"v12/matched205/{band}.json").read_text())["layers"]
    folders = HST_OUTPUTS / "v12/layers", rows, HST_OUTPUTS / "v6/groups"
    return chipsky.Layout(SHAPE, CHIPS, TILTED, turn, offset, *folders)


def blue(p):
    """F439W and F336W: starlet denoise. F336W also loses the sky dome of its chips."""
    dest = out_folder(p, "blue")
    for b in BLUE:
        a = denoise.starlet_layer(mosaic(b)).astype("f4")
        head = fits.getheader(mosaic(b), "SCI")
        head["HISTORY"] = "Starlet denoise (Toolkit.denoise.multiscale)."
        if b == "F336W":
            s = chip_layout(b)
            sources = HST_OUTPUTS / "v12/matched205/F555W.fits", HST_OUTPUTS / "v8/NUV_all.fits"
            data = chipsky.measure(s, *sources)
            sky, report = chipsky.correction(s, data, original(b)[1])
            a = (a - sky).astype("f4")
            head["HISTORY"] = "Shared chip dome, one chip plane and small chip constants removed."
            (dest / f"{b}.json").write_text(json.dumps(report, indent=2))
        hdus = fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(a, head, name="DISPLAY")])
        hdus.writeto(dest / f"{b}.fits", checksum=True, overwrite=True)
        print(b, "blue layer", flush=True)


def quiet(p, *bands):
    """F555W and F814W: GraXpert where the noise exceeds the usual grain."""
    dest = out_folder(p, "quiet")
    for b in bands or HST:
        level = denoise.network_layer(mosaic(b), p.work / "network", dest, config.GRAXPERT)
        print(b, "grain", round(level, 5), flush=True)


def rims():
    """Level offsets beside the WFPC2 chip rims, by exposure group."""
    table = json.loads((HST_OUTPUTS / "v6/edges.json").read_text())
    out = {}
    for b in HST:
        rows = json.loads(mosaic(b).with_suffix(".json").read_text())["layers"]
        for name in (row["name"] for row in rows if "6483" in row["name"]):
            out[name] = table[f"{b}_{'PC1' if name.endswith('_1') else 'WF'}"]
    return out


def defects(p, *kinds):
    """Find bad pixels, gaps and missing corners of all seven bands."""
    dest = out_folder(p, "defects")
    kinds = kinds or ("optical", "blue", "miri")
    if "optical" in kinds:
        optical_defects(dest)
    if "blue" in kinds:
        blue_defects(p, dest)
    if "miri" in kinds:
        info = json.loads(have(p, "miri", "wide.json").read_text())
        for b in MIRI:
            a, ref, _ = read(have(p, "miri", f"{b}.fits"))
            other, w, _ = read(official(p, b))
            other = repair.resample(other, w, ref, a.shape, info[b]["shift_px"])
            fix, code, count = repair.compare(a, other)
            repair.save(dest, b, fix, (code > 0).astype("f4"), code, {"compact": count})


def optical_defects(dest):
    raw, table = {b: original(b) for b in HST}, rims()
    pairs, stacks, made, full = (HST[::-1], HST), {}, {}, {}
    for band, second in pairs:
        path = mosaic(band)
        layers = path.parents[1] / "layers"
        stacks[band] = groups.Stack.read(layers, path.with_suffix(".json"), SHAPE, table)
        made[band] = groups.defects(stacks[band], *raw[band], raw[second][0], [STAR_GROUP])
    for band, _ in pairs:
        fix, code, _ = made[band]
        full[band] = repair.trusted(raw[band][0], fix, code)
    for band, second in pairs:
        fix, code, info = made[band]
        info |= repair.complete(fix, code, full[band], full[second])
        less = groups.spikes(stacks[band], raw[band][1], SPIKES[band])
        less[code > 0] = np.where(code == 4, less, 0)[code > 0]
        repair.save(dest, band, fix, (code > 0).astype("f4"), code, info, less)


def blue_defects(p, dest):
    v, i = (repair.repair(read(have(p, "quiet", f"{b}.fits"))[0], b, masks(p, b)) for b in HST)
    calm = repair.quiet(v) & repair.quiet(i)
    for b in BLUE:
        a = read(have(p, "blue", f"{b}.fits"))[0]
        clean, low = repair.specks(a, original(b)[1], calm)
        code = np.where(low, 2, 0).astype("uint8")
        out, share, base = repair.cover(clean, v, i, RIM[b])
        code[share > 0] = 6
        alpha = np.where(code > 0, 1, 0)
        repair.save(dest, b, out, alpha, code, {"relation": base.tolist()})


def repaired(p):
    """Apply the repairs to every band."""
    dest = out_folder(p, "repaired")
    for step, bands in (("quiet", HST), ("blue", BLUE), ("miri", MIRI)):
        for b in bands:
            repair.apply(have(p, step, f"{b}.fits"), b, masks(p, b), dest / f"{b}.fits")


def sharp(p):
    """MIRI: PSF of each band, and a mild deconvolution of F770W."""
    dest, info = out_folder(p, "sharp"), {}
    (dest / "PSF").mkdir(exist_ok=True)
    cat, data = catalog(p.data / GAIA), config.STPSF_DATA

    def width(a, w):
        found = [v[2] for v in measure_stars(a, w, cat, w).values()]
        return float(np.median([v for v in found if v < 0.6]))

    for b in MIRI:
        with fits.open(repaired_path(p, b)) as h:
            a, w = h[0].data.astype("f4"), WCS(h[0].header)
            files = (
                data / "jwst_pupil_RevW_npix1024.fits",
                data / f"MIRI/filters/{b}_throughput.fits",
            )
            base = deconvolve.diffraction(*files, PIX, PUPIL_ANGLE, PIXELS)
            # F1130W and F1500W show only noise in the residual of the star cores.
            psf, soft, used = deconvolve.build_psf(a, base, TRAIN, residual=b == "F770W")
            head = fits.Header({"PIXSCALE": PIX, "FILTER": b})
            fits.writeto(dest / f"PSF/{b}_psf.fits", psf, head, checksum=True, overwrite=True)
            if b not in SHARP:
                continue
            check = [q for xy in CHECK if (q := deconvolve.fit_star(a, xy, psf))]
            s, _ = deconvolve.noise(a)
            z = deconvolve.deconvolve(a, psf, s, **SHARP[b])
            info[b] = SHARP[b] | {"noise": s, "psf_blur_px": soft, "psf_stars": len(used)}
            info[b]["check_rms_over_peak"] = [float(q["rms"]) for q in check]
            info[b] |= {"fwhm_before": width(a, w), "fwhm_after": width(z, w)}
            h[0].data = z
            h[0].header["DECONV"] = ("RL core", "Mild MIRI core deconvolution")
            h[0].header["RLSTEPS"] = (SHARP[b]["steps"], "Damped Richardson-Lucy steps")
            h[0].header["STARFWHM"] = (info[b]["fwhm_after"], "[arcsec] median of stars")
            h.writeto(dest / f"{b}.fits", checksum=True, overwrite=True)
            print(b, json.dumps(info[b]), flush=True)
    (dest / "deconv.json").write_text(json.dumps(info, indent=2))


def star_options(kind):
    """Galaxies beside stars, scars and the filter ghost, for starlayer.split."""
    from targets import ic2163 as target

    return {"kind": kind, "spots": target.SPOTS if kind == "hst" else (), **target.STARS}


def stars(p, *bands):
    """Split every repaired band into a starless layer and its foreground stars."""
    from targets import ic2163 as target

    dest, path = out_folder(p, "stars"), p.work / "stars/catalogue.json"
    if not bands or not path.exists():
        # Trails are measured before the edge repair, which changes some by a pixel or two.
        planes = [have(p, "quiet", f"{b}.fits") for b in HST]
        images, head = [read(path)[0] for path in planes], fits.getheader(planes[0], "SCI")
        table = catalog(p.data / GAIA)
        rows = starlayer.catalogue(table, head, images, target.COLUMNS)
        path.write_text(json.dumps(rows, indent=1))
        del images
    rows = json.loads(path.read_text())
    for b in bands or HST + BLUE + MIRI:
        a, ref, unit = read(repaired_path(p, b))
        kind = "hst" if b in HST else "blue" if b in BLUE else "miri"
        starless, layer, mask, notes = starlayer.split(a, rows, **star_options(kind))
        head = ref.to_header()
        head["BUNIT"], head["FILTER"] = unit, b
        planes = {"STARLESS": starless, "STARS": layer, "MASK": mask}
        starlayer.save(dest / f"{b}.fits", planes, head, notes)
        print(b, "stars changed", round(float((mask > 0).mean()) * 100, 3), "%", flush=True)


def leave_alone(p, size=80):
    """Repaired areas that hold no sharp data: broad fills and rebuilt cores."""
    out = np.zeros(SHAPE, "u1")
    for b in HST:
        code = fits.getdata(have(p, "defects", f"{b}.fits"), "CODE")
        out |= np.isin(code, (6, 7)).astype("u1")
        label, stat = cv2.connectedComponentsWithStats((code == 2).astype("u1"))[1:3]
        out |= ((stat[:, 4] >= size)[label] & (code == 2)).astype("u1")
    return out


def starless(p):
    """F555W and F814W: repaired and starless with all their grain, for the restoration."""
    dest = out_folder(p, "starless")
    rows = json.loads(have(p, "stars", "catalogue.json").read_text())
    protect = leave_alone(p) > 0
    for b in HST:
        with fits.open(mosaic(b)) as h:
            a, w = h["SCI"].data.astype("f4"), h["WHT"].data.astype("f4")
            head, plain = h["SCI"].header.copy(), h["WHT"].header.copy()
        gone = ~np.isfinite(a) | ~(w > 0)
        a = repair.repair(np.where(gone, np.nan, a), b, masks(p, b))
        a, _, mask, _ = starlayer.split(a, rows, **star_options("hst"))
        protect |= mask > 0
        head["HISTORY"] = "Edges repaired, foreground stars removed, not denoised."
        planes = [
            fits.PrimaryHDU(),
            fits.ImageHDU(a.astype("f4"), head, name="SCI"),
            fits.ImageHDU(np.where(gone, 0, w), plain, name="WHT"),
            fits.ImageHDU(mask, name="STARMASK"),
        ]
        fits.HDUList(planes).writeto(dest / f"{b}.fits", overwrite=True)
        print(b, "starless", flush=True)
    fits.writeto(dest / "protect.fits", protect.astype("u1"), overwrite=True)


def profiles(p):
    """F555W and F814W: median profile of the same isolated stars."""
    matched.measure({b: mosaic(b) for b in HST}, out_folder(p, "profiles"), PIX)


def restored(p, *bands):
    """F555W and F814W: sharpen both to one star profile, then GraXpert."""
    dest = out_folder(p, "restored")
    matched.run(
        {b: have(p, "starless", f"{b}.fits") for b in HST},
        {b: have(p, "profiles", f"{b}_psf.fits") for b in HST},
        p.work / "network_restored",
        dest,
        config.GRAXPERT,
        PIX,
        fits.getdata(have(p, "starless", "protect.fits")),
        bands,
    )


def write(path, a, ref, unit, band, note):
    head = ref.to_header()
    head["BUNIT"], head["FILTER"], head["HISTORY"] = unit, band, note
    planes = [fits.PrimaryHDU(), fits.ImageHDU(a.astype("f4"), head, name="DISPLAY")]
    fits.HDUList(planes).writeto(path, checksum=True, overwrite=True)


def bands(p):
    """Collect the starless bands, star layers and grain that the picture needs."""
    dest, soft = out_folder(p, "bands"), {}
    rows = json.loads(have(p, "stars", "catalogue.json").read_text())
    for b in HST:
        with fits.open(have(p, "stars", f"{b}.fits")) as h:
            soft[b], layer = h["STARLESS"].data.astype("f4"), h["STARS"].data
            ref, unit = WCS(h["STARLESS"].header), h["STARLESS"].header["BUNIT"]
            write(dest / f"{b}_stars.fits", layer, ref, unit, b, "Foreground stars.")
        shutil.copyfile(have(p, "stars", f"{b}.json"), dest / f"{b}.json")
        a = fits.getdata(have(p, "restored", f"{b}.fits"), "SCI").astype("f4")
        note = "Starless, repaired, deconvolved, then denoised."
        write(dest / f"{b}.fits", a, ref, unit, b, note)
        with fits.open(have(p, "starless", f"{b}.fits")) as h:
            raw, use = h["SCI"].data.astype("f4"), (h["WHT"].data > 0) & (h["STARMASK"].data == 0)
        grain = denoise.removed_grain(raw, soft[b], use)
        note = "Undenoised minus denoised light. Outliers above 5 local sigma set to 0."
        write(dest / f"{b}_grain.fits", grain, ref, unit, b, note)
    a, ref, unit = read(have(p, "sharp", "F770W.fits"))
    a, layer, _, notes = starlayer.split(a, rows, **star_options("miri"))
    write(dest / "F770W_sharp.fits", a, ref, unit, "F770W_sharp", "Starless.")
    write(dest / "F770W_sharp_stars.fits", layer, ref, unit, "F770W_sharp", "Foreground stars.")
    (dest / "F770W_sharp.json").write_text(json.dumps(notes))
    for b in BLUE + MIRI:
        with fits.open(have(p, "stars", f"{b}.fits")) as h:
            a, head = h["STARLESS"].data.astype("f4"), h["STARLESS"].header
            ref, unit = WCS(head), head["BUNIT"]
        if b in BLUE:
            # The saved corners were estimated while the bleed trails were still there.
            sci, wht = original(b)
            a[~(np.isfinite(sci) & (wht > 0))] = np.nan
            a, share, _ = repair.cover(a, soft["F555W"], soft["F814W"], RIM[b])
            print(b, "estimated share", round(float(share.mean()), 4), flush=True)
        write(dest / f"{b}.fits", a, ref, unit, b, "Starless, edges repaired.")


STEPS = (
    columns,
    plane,
    flat,
    miri,
    blue,
    quiet,
    defects,
    repaired,
    sharp,
    stars,
    starless,
    profiles,
    restored,
    bands,
)
