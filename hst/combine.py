"""Same-filter mosaic of layers at one effective resolution, with relative noise weights."""

import json

import cv2
import numpy as np
from astropy.io import fits

from hst.measure import confidence, read
from hst.project import UNIT


def reference(measures, family):
    """Typical star width of each layer in pixels, pulled to its camera when stars are few."""
    bins = {}
    samples = {}
    for path in measures.glob("*.npz"):
        s = np.load(path)["stars"]
        widths = s[:, 2] if len(s) else []
        samples[path.stem] = widths
        bins.setdefault(family(path.stem), []).extend(widths)
    estimates = {}
    for name, s in samples.items():
        base = np.percentile(bins[family(name)], 32)
        w = min(len(s) / 45, 0.72)
        if len(s) < 5:
            w = 0
        value = (1 - w) * base + w * np.percentile(s, 32) if w else base
        estimates[name] = (float(value), len(s))
    return estimates


def blur(a, s):
    if s < 0.15:
        return a
    return cv2.GaussianBlur(a, (0, 0), s, borderType=cv2.BORDER_CONSTANT)


def match(a, conf, s):
    ok = np.isfinite(a) & (conf > 0)
    gain = blur(np.where(ok, conf, 0), s)
    value = blur(np.where(ok, a * conf, 0), s)
    return np.divide(value, gain, out=np.full_like(value, np.nan), where=ok & (gain > 0))


def noise(a, ok):
    # Differences over 0.4 arcsec in the dimmer half, at the actual matched resolution.
    use = ok[:, 8:] & ok[:, :-8]
    diff = (a[:, 8:] - a[:, :-8])[use][::4]
    level = (a[:, 8:] + a[:, :-8])[use][::4]
    d = diff[level <= np.median(level)]
    return float(1.4826 * np.median(abs(d - np.median(d))) / np.sqrt(2))


def distance(conf, size):
    """Pixels to the border of the coverage. Gaps up to `size` do not count."""
    mask = (conf > 0.18).astype("uint8")
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((size, size), "uint8"))
    return cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]


def feather(c):
    return np.maximum(0.0001, np.clip((distance(c, 13) - 5) / 35, 0, 1) ** 2)


def rim_profile(samples):
    # Limit the correction to bins that independently show the same signed deficit.
    values = [b if abs(t - b) < abs(t) and b < 0 and d < 32 else 0.0 for d, b, t, n in samples]
    return [s[0] for s in samples] + [40.0], values + [0.0]


def rim_bias(c, sl, shape, samples):
    """Rim deficit of a layer. It fades out where the layer is cut by the mosaic edge."""
    bias = np.interp(distance(c, 11), *rim_profile(samples)).astype("f4")
    up, down = np.arange(40), np.arange(40)[::-1]
    bias[:40] *= np.minimum(1, (up + sl[0].start) / 40)[:, None]
    bias[-40:] *= np.minimum(1, (down + shape[0] - sl[0].stop) / 40)[:, None]
    bias[:, :40] *= np.minimum(1, (up + sl[1].start) / 40)
    bias[:, -40:] *= np.minimum(1, (down + shape[1] - sl[1].stop) / 40)
    return bias


def combine(path, layers, grid, band, record, widths, target, family, edges=None, notes=()):
    """Write one mosaic and a JSON file with the parameters of its layers.

    record: names and sky constants to subtract. widths: from `reference`. target: star
    width in pixels. edges: rim profiles by "<band>_<camera>".
    """
    top = np.zeros(grid.shape, "f4")
    den = np.zeros_like(top)
    ctx = np.zeros(grid.shape, "i4")
    rows = []
    for i, (name, offset) in enumerate(zip(record["names"], record["subtract"], strict=True)):
        a, wt, sl = read(layers / (name + ".fits"))
        c = confidence(wt)
        fwhm, n = widths[name]
        if fwhm > target:
            raise ValueError("Star width above the target: " + name)
        sigma = np.sqrt(max(0, target**2 - fwhm**2)) / 2.355
        m = match(a - offset, c, sigma)
        rim = (edges or {}).get(f"{band}_{family(name)}")
        if rim:
            m -= rim_bias(c, sl, grid.shape, rim)
        ok = np.isfinite(m)
        if not np.array_equal(ok, wt > 0):
            raise ValueError("Support change")
        scatter = noise(m, ok & (c > 0.76))
        if not (scatter > 0):
            raise ValueError(name)
        w = c * feather(c) / (scatter * scatter)
        top[sl] += np.where(ok, m, 0) * w
        den[sl] += w
        ctx[sl][ok] |= 1 << i
        rows.append(
            {
                "name": name,
                "bit": 1 << i,
                "subtract": offset,
                "fwhm": fwhm,
                "n": n,
                "sigma": sigma,
                "noise": scatter,
                "pixels": int(ok.sum()),
            }
        )
    out = np.divide(top, den, out=np.full_like(top, np.nan), where=den > 0)
    if not np.array_equal(np.isfinite(out), ctx != 0):
        raise ValueError("Bad footprint")
    h = grid.wcs().to_header()
    h["FILTER"] = band
    h["PSFTARG"] = (target * grid.scale, "Approximate target FWHM in arcseconds")
    h["HISTORY"] = "Empirical continuum offsets, Gaussian PSF approximation."
    h["HISTORY"] = "Relative weights include edge taper. Not formal inverse variance."
    h["HISTORY"] = "No synthetic fill. Each SRCnn is a zero-based CTX bit."
    for note in notes:
        h["HISTORY"] = note
    for i, row in enumerate(rows):
        h[f"SRC{i:02}"] = row["name"]
    hdus = [fits.PrimaryHDU()]
    planes = {"SCI": out, "WHT": den, "CTX": ctx, "FOOTPRINT": (ctx != 0).astype("uint8")}
    for key, z in planes.items():
        head = h.copy()
        if key == "SCI":
            head["BUNIT"] = UNIT
        hdus.append(fits.ImageHDU(z, head, name=key))
    fits.HDUList(hdus).writeto(path, checksum=True, overwrite=True)
    stats = {
        "layers": rows,
        "pixels": int(np.isfinite(out).sum()),
        "negative": int((out < 0).sum()),
        "levels": np.nanpercentile(out, [0.5, 2, 50, 99.5, 99.99]).tolist(),
        "target": target,
    }
    path.with_suffix(".json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    print(band, stats["pixels"], np.round(stats["levels"], 3), flush=True)


def layer_rows(path):
    return json.loads(path.with_suffix(".json").read_text())["layers"]


def anchor(layers, name, record, shape):
    """Sky constant of a new layer: median difference from its same-filter neighbors.

    1 arcsec cells, faint half only."""
    cells = tuple(n // 20 for n in shape)

    def coarse(key, offset):
        a, wt, sl = read(layers / (key + ".fits"))
        c = confidence(wt)
        ok = np.isfinite(a) & (c > 0.5)
        full, use = np.zeros(shape, "f4"), np.zeros(shape, "f4")
        full[sl], use[sl] = np.where(ok, a - offset, 0), ok
        blocks = (cells[0], 20, cells[1], 20)
        crop = np.s_[: cells[0] * 20, : cells[1] * 20]
        total = use[crop].reshape(blocks).sum((1, 3))
        value = full[crop].reshape(blocks).sum((1, 3)) / np.maximum(total, 1)
        return np.where(total > 300, value, np.nan)

    new = coarse(name, 0)
    found = []
    for key, offset in zip(record["names"], record["subtract"], strict=True):
        old = coarse(key, offset)
        both = np.isfinite(new) & np.isfinite(old)
        if both.sum() < 12:
            continue
        faint = both & (old <= np.median(old[both]))
        d = (new - old)[faint]
        found.append((key, len(d), float(np.median(d)), float(np.std(d))))
    if not found:
        raise ValueError("No overlap for " + name)
    counts = np.array([row[1] for row in found], float)
    return float(np.average([row[2] for row in found], weights=counts)), found


def adopt(layers, band, record, widths, shape, family):
    """Fit an earlier calibration to the layers present on a new frame.

    Layers outside the frame drop out. New ones get an `anchor` constant and the usual
    width of their camera. Changes `widths` in place."""
    here = {p.stem for p in layers.glob(band + "_*.fits")}
    report = {"missing": sorted(set(record["names"]) - here), "new": {}}
    keep = [i for i, n in enumerate(record["names"]) if n in here]
    record = {k: [record[k][i] for i in keep] for k in ("names", "subtract")}
    for name in sorted(here - set(record["names"])):
        value, found = anchor(layers, name, record, shape)
        if name not in widths:
            peers = [v[0] for k, v in widths.items() if family(k) == family(name)]
            widths[name] = (float(np.median(peers)), 0)
        record["names"].append(name)
        record["subtract"].append(value)
        report["new"][name] = {"subtract": value, "overlap": found}
    return record, report
