"""Compare GraXpert AI denoising with a weight-aware starlet denoise on the HST V9 layers.

Every method reads the signed linear SCI layer, changes only pixel values, and restores
the original NaN footprint. The coarse starlet residual is never touched, so the
multiscale method cannot shift the background.

Example, from the repository root:
  python -m scripts.ic2163_denoise trial "$ROOT/HST/V9_IC2163/recommended205/F555W.fits" \
      --work WORK --graxpert ~/tools/graxpert/run.sh
  python -m scripts.ic2163_denoise save INPUT --work WORK --out OUTPUT_DIR
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from scipy.optimize import least_squares

KERNEL = np.array([1, 4, 6, 4, 1], "f4") / 16
SCALES = 5
# V10 used 3.6 to 1.8 from fine to coarse with the same smoothed local power test.
THRESHOLDS = (2.8, 2.6, 2.4, 2.2, 2.0)
MODEL = "3.0.2"
# How strong whitened pixel noise looks to GraXpert after its own scaling. On an F555W
# crop with known truth, 0.0015 to 0.006 cleaned correlated grain. At 0.025 and in raw
# noisy layers the network kept grain blobs as if they were stars.
GRAIN = 0.006
PATCH = np.s_[800:920, 2400:2500]
NEAR = np.s_[960:1080, 2650:2800]


def gauss(a, s):
    return cv2.GaussianBlur(a, (0, 0), s, borderType=cv2.BORDER_REFLECT)


def smooth(a, step):
    k = np.zeros(4 * step + 1, "f4")
    k[::step] = KERNEL
    return cv2.sepFilter2D(a, -1, k, k, borderType=cv2.BORDER_REFLECT)


def starlet(a, scales=SCALES):
    planes = []
    for j in range(scales):
        nxt = smooth(a, 2**j)
        planes.append(a - nxt)
        a = nxt
    return planes, a


def fill(a):
    """Replace missing pixels by a normalized local mean so filters can run."""
    ok = np.isfinite(a)
    out = np.where(ok, a, 0).astype("f4")
    if ok.all():
        return out, ok
    num, den, guess = out.copy(), ok.astype("f4"), np.zeros_like(out)
    todo = ~ok
    for s in (2, 8, 32, 128):
        d = gauss(den, s)
        use = todo & (d > 0.02)
        guess[use] = (gauss(num, s) / np.maximum(d, 1e-6))[use]
        todo &= ~use
    out[~ok] = guess[~ok]
    return out, ok


def mad(x):
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def blocks(a, n=24):
    h, w = a.shape[0] // n, a.shape[1] // n
    return a[: h * n, : w * n].reshape(h, n, w, n).swapaxes(1, 2).reshape(h, w, -1)


def local_scatter(band, n=24):
    """Largest block MAD among neighbours, so a noisy side keeps its own level."""
    b = 1.4826 * np.median(np.abs(blocks(band, n)), axis=2).astype("f4")
    b = cv2.dilate(b, np.ones((3, 3), "u1"))
    return cv2.resize(b, band.shape[::-1], interpolation=cv2.INTER_LINEAR)


def normal(weight):
    """Pixels outside tapered edges. WHT units differ between bands."""
    return weight > min(32, 0.3 * float(np.median(weight)))


def noise_maps(a, weight):
    """Per-scale noise from WHT, capped by the scatter actually present.

    WHT includes an edge taper and overstates noise there. Structure can only raise
    the measured scatter, so the smaller of the two never treats an arm as noise.
    """
    planes, _ = starlet(a)
    base = 1 / np.sqrt(np.maximum(weight, 1e-3))
    faint = gauss(a, 12)
    good = blocks(normal(weight).astype("f4")).mean(2) > 0.99
    dark = blocks(faint).mean(2)
    use = good & (dark < np.percentile(dark[good], 25))
    maps, factors = [], []
    for j, p in enumerate(planes):
        ratio = 1.4826 * np.median(np.abs(blocks(p * np.sqrt(weight))), axis=2)
        c = float(np.median(ratio[use]))
        model = c * np.sqrt(gauss(np.minimum(base, 10) ** 2, max(1, 2**j)))
        maps.append(np.minimum(model, local_scatter(p, max(24, 8 * 2**j))))
        factors.append(c)
    return maps, factors


def multiscale(a, maps, floor=0.12, level=None):
    """Shrink insignificant starlet coefficients.

    level is the grain to leave in the finest plane. Places already below it are kept,
    so the strength follows the local noise. None applies the same floor everywhere.
    """
    planes, out = starlet(a)
    for j, (p, s) in enumerate(zip(planes, maps)):
        s = np.maximum(s, 1e-5)
        z = p / s
        power = np.sqrt(gauss(np.minimum(np.abs(z), 12) ** 2, max(0.9, 0.6 * 2**j)))
        t = THRESHOLDS[j]
        m = np.clip((power - 0.6 * t) / (0.5 * t), 0, 1)
        m = m * m * (3 - 2 * m)
        # Dark detail must flank a bright peak or belong to something extended.
        # Otherwise single noise troughs survive as black specks.
        peak = np.clip((z - 3.5) / 2, 0, 1)
        width = 4 * 2**j + 1
        near = cv2.dilate(peak, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width)))
        wide = np.sqrt(gauss(np.minimum(np.abs(z), 4) ** 2, 2.5 * 2**j))
        near = np.maximum(near, np.clip((wide - 1.35) / 0.5, 0, 1))
        m = np.where(z < 0, np.maximum(m, np.clip((-z - 3.5) / 2, 0, 1)) * near, np.maximum(m, peak))
        rest = floor
        if level is not None:
            rest = np.maximum(floor, np.minimum(1, level / np.maximum(maps[0], 1e-5)))
        out = out + p * (m + (1 - m) * rest)
    return out


def blend(a, clean, maps, level):
    """Use the denoised value only where the local noise exceeds the target grain."""
    s = np.maximum(gauss(maps[0], 2), 1e-5)
    return a + (1 - np.minimum(1, level / s)) * (clean - a)


def to_unit(a):
    """Reversible linear map into 0..1. GraXpert clips anything outside."""
    lo = float(a.min())
    span = float(a.max()) - lo
    lo -= 0.001 * span
    span *= 1.002
    return ((a - lo) / span).astype("f4"), lo, span


def graxpert(a, work, name, run, strength=1.0):
    """Run the official command line on one full frame and undo the scaling.

    An existing output with this name is reused. Start a new work folder when the input
    or the test frame changes.
    """
    dst = work / (name + "_out.fits")
    unit, lo, span = to_unit(a)
    if not dst.exists():
        src = work / (name + ".fits")
        fits.writeto(src, unit, overwrite=True)
        cmd = [run, "-cli", "-cmd", "denoising", "-ai_version", MODEL]
        cmd += ["-strength", str(strength), "-gpu", "true", "-batch_size", "4"]
        cmd += ["-output", dst.stem, str(src)]
        with open(work / (name + ".log"), "w") as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=log, cwd=work)
        src.unlink()
    out = fits.getdata(dst).astype("f4")
    assert out.shape == a.shape
    return out * span + lo


def whiten(a, maps):
    """Remove broad light and divide by local noise so grain is uniform."""
    wide = gauss(a, 24)
    s = np.maximum(gauss(maps[0], 1.5), 1e-3)
    return (a - wide) / s, wide, s


def carrier(shape, grain_level):
    """Smooth wave that sets how strong the grain looks to the network.

    GraXpert scales each frame by 0.04 / MAD. Whitened pixel noise is about 1 / 0.31,
    and a large wave of known amplitude fixes the MAD. It is subtracted afterwards.
    """
    amplitude = 0.04 / 0.31 / grain_level * np.sqrt(2)
    y, x = np.mgrid[: shape[0], : shape[1]].astype("f4")
    return (amplitude * np.sin(2 * np.pi * (x + 0.37 * y) / 1200)).astype("f4")


def mesh(a, size=3):
    """Two-pixel checkerboard and stripes, by demodulating the Nyquist frequencies."""
    y, x = np.indices(a.shape) % 2
    found = np.zeros_like(a)
    for odd in ((x + y) % 2, x, y):
        sign = (1 - 2 * odd).astype("f4")
        found += gauss(a * sign, size) * sign
    return found


def graxpert_even(a, maps, work, name, run, grain_level=GRAIN):
    z, wide, s = whiten(a, maps)
    wave = carrier(a.shape, grain_level)
    out = graxpert(z + wave, work, name, run) - wave
    # The network adds a faint two-pixel mesh in noisy areas. These layers are blurred
    # to 0.2 arcsec and hold no signal there, so remove only that pattern.
    return wide + s * (out - mesh(np.clip(out, -20, 20)))


def grain(shape, level, rng):
    """Correlated noise like one resampled PC1 layer (PSF matching sigma 1.17 px)."""
    n = gauss(rng.normal(size=shape).astype("f4"), 1.2)
    return n / n.std() * level


# ---------------------------------------------------------------- test frame

ZONES = {"arm": np.s_[1440:1760, 2080:2400], "spiral": np.s_[1500:1820, 3300:3620]}
FLAT = np.s_[150:470, 200:520]
# Smooth light with patch noise and many sources, because the real patch holds few.
STARS = np.s_[520:840, 200:520]
SNR = (3, 5, 8, 15)


def positions(region, step=34, edge=14):
    y0, y1, x0, x1 = region
    return [
        (y, x)
        for y in range(y0 + edge, y1 - edge, step)
        for x in range(x0 + edge, x1 - edge, step)
    ]


def psf(dy, dx, fwhm=4.2):
    return np.exp(-(dy**2 + dx**2) * 4 * np.log(2) / fwhm**2)


def filament(shape, y, x, length, peak, fwhm=5.0):
    """Gently curved ridge with smooth ends."""
    yy, xx = np.mgrid[: shape[0], : shape[1]].astype("f4")
    t = (xx - x) / length
    mid = y + 7 * np.sin(np.pi * t)
    end = 1 / (1 + np.exp(-(xx - x - 4) / 2)) / (1 + np.exp((xx - x - length + 4) / 2))
    return peak * np.exp(-((yy - mid) ** 2) * 4 * np.log(2) / fwhm**2) * end


def build_test(a, weight, maps, seed=5):
    """Same frame with known additions. Returns image, weight and the truth records."""
    rng = np.random.default_rng(seed)
    z, w = a.copy(), weight.copy()
    # WHT alone overstates the patch noise by about 1.5, so match measured scatter.
    unit = np.pad(grain((400, 400), 1.0, rng), 60, mode="reflect")
    level = high(a, PATCH) / high(unit, np.s_[60:460, 60:460])
    truth = {}
    for name, sl in ZONES.items():
        truth[name] = a[sl].copy()
        z[sl] += grain(a[sl].shape, level, rng)
        w[sl] = 1 / (1 / np.maximum(w[sl], 1e-3) + level**2)
    for name, sl in (("flat", FLAT), ("stars", STARS)):
        truth[name] = gauss(a, 40)[sl].copy()
        z[sl] = truth[name] + grain(truth[name].shape, level, rng)
        w[sl] = 1 / level**2
    # Finest-plane noise is about 0.31 of the pixel noise for this resampling.
    pix = maps[0] / 0.31
    added = np.zeros_like(a)
    sources = []
    regions = {"patch": (800, 940, 2385, 2520), "covered": (960, 1200, 2700, 3000)}
    regions["stars"] = (520, 840, 200, 520)
    n = 0
    for name, region in regions.items():
        for y, x in positions(region):
            if name == "patch" and np.median(weight[y - 4 : y + 5, x - 4 : x + 5]) > 0.3 * np.median(weight[NEAR]):
                continue
            snr = SNR[n % len(SNR)]
            n += 1
            local = float(np.median(pix[y - 3 : y + 4, x - 3 : x + 4]))
            peak = snr * (level if name == "stars" else local)
            yy, xx = np.mgrid[y - 12 : y + 13, x - 12 : x + 13]
            added[y - 12 : y + 13, x - 12 : x + 13] += peak * psf(yy - y, xx - x)
            sources.append({"region": name, "y": y, "x": x, "snr": snr, "peak": peak})
    lines = []
    for name, y, x, length in (
        ("patch", 948, 2395, 90),
        ("covered", 1230, 2720, 130),
        ("flat", 230, 260, 130),
        ("flat", 390, 260, 130),
    ):
        k = 1.5 if (name, y) != ("flat", 390) else 0.8
        ref = level if name == "flat" else float(np.median(pix[y : y + 7, x : x + length]))
        sub = np.s_[y - 24 : y + 34, x - 12 : x + length + 12]
        shape = (58, length + 24)
        added[sub] += filament(shape, 24, 12, length, k * ref)
        lines.append(
            {"region": name, "y": y, "x": x, "length": length, "snr": k, "peak": k * ref}
        )
    z = z + added
    return z, w, {"truth": truth, "sources": sources, "lines": lines, "level": level}


# ---------------------------------------------------------------- measurement


def high(a, sl):
    y, x = sl
    pad = np.s_[max(0, y.start - 16) : y.stop + 16, max(0, x.start - 16) : x.stop + 16]
    v = a[pad]
    d = v - gauss(v, 4)
    oy, ox = y.start - pad[0].start, x.start - pad[1].start
    return mad(d[oy : oy + y.stop - y.start, ox : ox + x.stop - x.start])


def plane_noise(a, sl):
    y, x = sl
    pad = np.s_[max(0, y.start - 64) : y.stop + 64, max(0, x.start - 64) : x.stop + 64]
    oy, ox = y.start - pad[0].start, x.start - pad[1].start
    planes, _ = starlet(a[pad], 4)
    inner = np.s_[oy : oy + y.stop - y.start, ox : ox + x.stop - x.start]
    return [mad(p[inner]) for p in planes]


def fit(cut):
    """Round Gaussian plus constant. Returns FWHM, peak and offset or None."""
    r = cut.shape[0] // 2
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    edge = np.hypot(yy, xx) >= r - 1
    b = float(np.median(cut[edge]))

    def model(p):
        return p[0] * psf(yy - p[1], xx - p[2], p[3]) + p[4]

    scale = max(float(cut[r, r] - b), 1e-6)
    try:
        s = least_squares(
            lambda p: ((model(p) - cut) / scale).ravel(),
            [scale, 0, 0, 4.2, b],
            bounds=([0, -2, -2, 1.5, -np.inf], [np.inf, 2, 2, 12, np.inf]),
            max_nfev=60,
        )
    except ValueError:
        return None
    ok = s.success and s.x[0] > 0 and s.x[3] < 11.5
    return (float(s.x[3]), float(s.x[0]), float(s.x[4])) if ok else None


def aperture(cut, radius=4):
    r = cut.shape[0] // 2
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    d = np.hypot(yy, xx)
    return float(np.sum(cut[d <= radius]) - np.sum(d <= radius) * np.median(cut[d >= 6]))


def catalogue(a, weight, maps):
    """Isolated compact peaks in the original image, chosen once for all methods."""
    d = gauss(a, 1.2) - gauss(a, 5)
    top = d == cv2.dilate(d, np.ones((15, 15), "u1"))
    snr = d / np.maximum(maps[1], 1e-5)
    y, x = np.nonzero(top & (snr > 12) & (weight > 0.5))
    rows, count = [], {}
    order = np.random.default_rng(1).permutation(len(y))
    for j, i in zip(y[order], x[order]):
        kind = int(np.searchsorted((25, 60), snr[j, i]))
        if count.get(kind, 0) >= 250:
            continue
        if min(j, i, a.shape[0] - j, a.shape[1] - i) < 20:
            continue
        q = fit(a[j - 7 : j + 8, i - 7 : i + 8])
        if q and 3.2 < q[0] < 6 and aperture(a[j - 7 : j + 8, i - 7 : i + 8]) > 0:
            rows.append((int(j), int(i), float(snr[j, i])))
            count[kind] = count.get(kind, 0) + 1
    return rows


def compact(a, z, rows):
    out = {}
    for name, lo, hi in (("bright", 60, 1e9), ("medium", 25, 60), ("faint", 12, 25)):
        w0, w1, f = [], [], []
        for j, i, s in rows:
            if not lo <= s < hi:
                continue
            sl = np.s_[j - 7 : j + 8, i - 7 : i + 8]
            q, p = fit(a[sl]), fit(z[sl])
            if q and p:
                w0.append(q[0])
                w1.append(p[0])
                f.append(aperture(z[sl]) / aperture(a[sl]))
        out[name] = {
            "n": len(f),
            "fwhm_in": 0.05 * float(np.median(w0)),
            "fwhm_out": 0.05 * float(np.median(w1)),
            "flux_ratio_16_50_84": np.percentile(f, [16, 50, 84]).tolist(),
        }
    return out


def recovery(base, test, record):
    """Response to the additions, plus contrast against the grain left behind."""
    d = test - base
    out = {}
    d[STARS] = test[STARS] - record["truth"]["stars"]
    for region in ("patch", "covered", "stars"):
        for snr in SNR:
            part = [s for s in record["sources"] if (s["region"], s["snr"]) == (region, snr)]
            if not part:
                continue
            peak, flux, seen = [], [], []
            for s in part:
                sl = np.s_[s["y"] - 7 : s["y"] + 8, s["x"] - 7 : s["x"] + 8]
                yy, xx = np.mgrid[-7:8, -7:8]
                ref = s["peak"] * psf(yy, xx)
                peak.append(d[sl][7, 7] / s["peak"])
                flux.append(aperture(d[sl]) / aperture(ref))
                q = fit(d[sl])
                seen.append(0.05 * q[0] if q else np.nan)
            out[f"{region}_{snr}"] = {
                "n": len(part),
                "peak_ratio": float(np.median(peak)),
                "flux_ratio": float(np.median(flux)),
                "flux_scatter": float(np.std(flux)),
                "fwhm": float(np.nanmedian(seen)),
            }
    for k, s in enumerate(record["lines"]):
        ridge = []
        ref = record["truth"]["flat"] if s["region"] == "flat" else None
        for i in range(s["x"] + 12, s["x"] + s["length"] - 12):
            y = int(round(s["y"] + 7 * np.sin(np.pi * (i - s["x"]) / s["length"])))
            v = test[y, i] - ref[y - 150, i - 200] if ref is not None else d[y, i]
            ridge.append(v / s["peak"])
        out[f"filament{k}_{s['region']}_{s['snr']}"] = float(np.mean(ridge))
    return out


def fidelity(test, noisy, record):
    """Compare zones degraded to patch noise with their clean originals."""
    out = {}
    level = record["level"]
    for name, sl in {**ZONES, "flat": FLAT}.items():
        t = record["truth"][name]
        inner = np.s_[24:-24, 24:-24]
        if name == "flat":
            inner = np.s_[130:216, 24:-24]  # clear of both filaments
        # Blur below the PSF scale so white pixel noise in the truth matters less.
        e = gauss(test[sl] - t, 1)[inner]
        e0 = gauss(noisy[sl] - t, 1)[inner]
        d = gauss(test[sl], 1.2) - gauss(test[sl], 5)
        r = gauss(t, 1.2) - gauss(t, 5)
        # Peaks as strong as a source at three and at one and a half times pixel noise.
        peaks = {}
        for label, k in (("strong", 3), ("weak", 1.5)):
            cut = k * level * 0.45
            box = np.ones((7, 7), "u1")
            top = (d == cv2.dilate(d, box)) & (d > cut)
            false = top & (cv2.dilate(r, np.ones((5, 5), "u1")) < 0.35 * d)
            real = (r == cv2.dilate(r, box)) & (r > cut)
            hit = real & (cv2.dilate(d, np.ones((5, 5), "u1")) > 0.5 * r)
            counts = (false, real, hit)
            peaks[label] = dict(
                zip(("false", "real", "kept"), (int(c[inner].sum()) for c in counts))
            )
        broad = [gauss(v[sl] - t, 4)[inner] for v in (test, noisy)]
        p, q = gauss(t, 1) - gauss(t, 8), gauss(test[sl], 1) - gauss(test[sl], 8)
        out[name] = {
            "rms_error_vs_input": float(np.sqrt(np.mean(e**2) / np.mean(e0**2))),
            "mad_error_vs_input": mad(e) / mad(e0),
            "broad_error_vs_input": float(broad[0].std() / broad[1].std()),
            "peaks": peaks,
            "detail_correlation": float(np.corrcoef(p[inner].ravel(), q[inner].ravel())[0, 1])
            if name != "flat"
            else None,
        }
    return out


def removed(a, z, maps):
    """Look for signal in the difference: correlation with input detail in bright arms."""
    d = a - z
    out = {}
    for name, sl in ZONES.items():
        n = np.maximum(maps[0][sl], 1e-5)
        detail = gauss(a, 1.2)[sl] - gauss(a, 6)[sl]
        lost = gauss(d[sl], 1.2) - gauss(d[sl], 6)
        strong = np.abs(detail) > np.percentile(np.abs(detail), 90)
        out[name] = {
            "std_over_noise": float(d[sl].std() / np.median(n)),
            "slope_on_strong_detail": float(
                np.sum(lost[strong] * detail[strong]) / np.sum(detail[strong] ** 2)
            ),
        }
    return out


def matched_gauss(a, target, sl):
    """Global Gaussian leaving the requested high-frequency scatter in sl."""
    lo, hi = 0.3, 12.0
    y, x = sl
    pad = np.s_[y.start - 60 : y.stop + 60, x.start - 60 : x.stop + 60]
    inner = (slice(60, 60 + y.stop - y.start), slice(60, 60 + x.stop - x.start))
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        v = gauss(a[pad], mid)
        if mad((v - gauss(v, 4))[inner]) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def methods(a, weight, work, tag, run, level=None, sigma=None):
    """All candidates for one input. level is the target grain in the finest plane."""
    maps, factors = noise_maps(a, weight)
    if level is None:
        level = float(np.median(maps[0][normal(weight)]))
    plain = graxpert(a, work, tag + "_plain", run)
    even = graxpert_even(a, maps, work, tag + "_norm", run)
    out = {
        "input": a,
        "gx50": a + 0.5 * (plain - a),
        "gx80": a + 0.8 * (plain - a),
        "gx100": plain,
        "gx_blend": blend(a, plain, maps, level),
        "gxn50": a + 0.5 * (even - a),
        "gxn80": a + 0.8 * (even - a),
        "gxn100": even,
        "gxn_blend": blend(a, even, maps, level),
        "ms_even": multiscale(a, maps, 0.12, level),
        "ms_light": multiscale(a, maps, 0.45),
        "ms_main": multiscale(a, maps, 0.2),
    }
    if sigma is None:
        sigma = matched_gauss(a, high(out["ms_main"], PATCH), PATCH)
    out["gauss"] = gauss(a, sigma)
    return out, maps, {"level": level, "gauss_sigma": sigma, "factors": factors}


def load(path, weight=None):
    """Read SCI and WHT. V10 and V11 images carry no weight, so it can come from V9."""
    with fits.open(path) as h:
        a = h["SCI" if "SCI" in h else 0].data.astype("f4")
    w = fits.getdata(weight or path, "WHT").astype("f4")
    a, ok = fill(a)
    return a, np.where(ok, w, 0).astype("f4"), ok


def trial(path, work, run, weight=None, prior=()):
    band = path.stem
    a, w, _ = load(path, weight)
    base, maps, info = methods(a, w, work, band, run)
    z, wz, record = build_test(a, w, maps)
    test, _, _ = methods(
        z, wz, work, band + "_test", run, info["level"], info["gauss_sigma"]
    )
    dark = np.s_[80:500, 90:760]
    rows = catalogue(a, w, maps)
    result = {**info, "sources_in_catalogue": len(rows), "test_noise": record["level"]}
    for name, v in base.items():
        result[name] = {
            "patch": high(v, PATCH),
            "near": high(v, NEAR),
            "dark": high(v, dark),
            "mesh": mad(mesh(v[620:748, 2420:2548])),
            "patch_planes": plane_noise(v, PATCH),
            "near_planes": plane_noise(v, NEAR),
            "compact": compact(a, v, rows),
            "recovery": recovery(v, test[name], record),
            "fidelity": fidelity(test[name], z, record),
            "removed": removed(a, v, maps) if name != "input" else None,
        }
    # Earlier results cannot be rerun on the test frame, so only direct checks apply.
    for other in prior:
        v = fill(fits.getdata(other).astype("f4"))[0]
        base["prior_" + other.stem] = v
        result["prior_" + other.stem] = {
            "patch": high(v, PATCH),
            "near": high(v, NEAR),
            "dark": high(v, dark),
            "patch_planes": plane_noise(v, PATCH),
            "near_planes": plane_noise(v, NEAR),
            "compact": compact(a, v, rows),
            "removed": removed(a, v, maps),
        }
    (work / (band + "_results.json")).write_text(json.dumps(result, indent=1))
    np.savez(work / (band + "_base.npz"), **{k: v[600:1300, 2100:3100] for k, v in base.items()})
    np.savez(
        work / (band + "_test.npz"),
        **{f"{k}|{n}": v[sl] for k, v in test.items() for n, sl in {**ZONES, "flat": FLAT}.items()},
        **{f"truth|{n}": t for n, t in record["truth"].items()},
    )
    return result


SAVED = {
    "graxpert_raw": "gx100",
    "graxpert_norm": "gxn100",
    "graxpert_blend": "gxn_blend",
    "multiscale_even": "ms_even",
}
NOTES = {
    "graxpert_raw": "GraXpert 3.0.2 on the linear layer, strength 1. Rejected control.",
    "graxpert_norm": "GraXpert 3.0.2 after WHT noise normalization, strength 1.",
    "graxpert_blend": "As graxpert_norm, used only where noise exceeds the usual grain.",
    "multiscale_even": "Starlet shrinkage, only where noise exceeds the usual grain.",
}


def save(path, work, run, out, weight=None):
    """Write full-frame candidates with the original grid, units and gaps."""
    band = path.stem
    a, w, ok = load(path, weight)
    with fits.open(path) as q:
        header = q["SCI" if "SCI" in q else 0].header.copy()
    for key in ("CHECKSUM", "DATASUM"):
        header.remove(key, ignore_missing=True)
    result, _, info = methods(a, w, work, band, run)
    for name, key in SAVED.items():
        z = np.where(ok, result[key], np.nan).astype("f4")
        h = header.copy()
        h["TRIAL"] = "V12-denoise"
        h["METHOD"] = name
        h["GRAINLEV"] = (info["level"], "Finest-plane grain kept by even and blend")
        h["HISTORY"] = NOTES[name]
        h["HISTORY"] = "Display trial. Not for photometry. REMOVED is input minus SCI."
        d = header.copy()
        d["EXTNAME"] = "REMOVED"
        gone = np.where(ok, a - result[key], np.nan).astype("f4")
        hdus = [fits.PrimaryHDU(), fits.ImageHDU(z, h, name="SCI")]
        hdus.append(fits.ImageHDU(gone, d, name="REMOVED"))
        dst = out / f"{band}_{name}.fits"
        fits.HDUList(hdus).writeto(dst, checksum=True)
        with fits.open(dst) as q:
            assert np.array_equal(np.isfinite(q["SCI"].data), ok)
            for key in ("CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2", "PC1_1", "PC1_2", "BUNIT"):
                assert q["SCI"].header[key] == header[key]


LABELS = {
    "input": "V9 input",
    "truth": "Original before added noise",
    "gx100": "GraXpert, raw layer",
    "gxn100": "GraXpert, noise-normalized",
    "gxn_blend": "GraXpert normalized, blended by WHT noise",
    "ms_even": "Multiscale by WHT noise",
    "ms_main": "Multiscale everywhere",
    "gauss": "Gaussian, same patch noise",
}


def tile(im, text, k):
    im = cv2.resize(np.clip(im, 0, 1), None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    im = np.rint(np.clip(im, 0, 1) * 255).astype("u1")
    im = cv2.copyMakeBorder(im, 28, 3, 3, 3, cv2.BORDER_CONSTANT, value=0)
    white = (255, 255, 255)
    cv2.putText(im, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, white, 1, cv2.LINE_AA)
    return im


def sheet(tiles, columns):
    rows = [tiles[i : i + columns] for i in range(0, len(tiles), columns)]
    return np.vstack([np.hstack(r) for r in rows])


def views(band, work, out):
    """Same crop and stretch for every panel. Removed signal uses a linear stretch."""
    base = np.load(work / (band + "_base.npz"))
    test = np.load(work / (band + "_test.npz"))
    top = float(np.percentile(base["input"], 99.2))
    noise = high(base["input"], np.s_[200:320, 300:400])
    crop = np.s_[120:460, 180:660]

    def st(x):
        k = 3 / max(noise * 4, 0.1)
        return np.arcsinh(k * np.maximum(x + 0.1, 0)) / np.arcsinh(k * (top + 0.1))

    keys = ["input", "gx100", "gauss", "gxn100", "gxn_blend", "ms_even"]
    patch = [tile(st(base[k][crop]), LABELS[k], 1.5) for k in keys]
    cv2.imwrite(str(out / f"{band}_patch.png"), sheet(patch, 3))
    keys = ["gx100", "gauss", "ms_main", "gxn100", "gxn_blend", "ms_even"]
    lost = [
        tile(0.5 + (base["input"] - base[k])[crop] / noise / 6, "Removed: " + LABELS[k], 1.5)
        for k in keys
    ]
    cv2.imwrite(str(out / f"{band}_removed.png"), sheet(lost, 3))
    keys = ["truth", "input", "gx100", "gauss", "gxn100", "gxn_blend", "ms_even", "ms_main"]
    for zone in ZONES:
        t = [
            tile(st(test[f"{k}|{zone}"]), LABELS[k].replace("V9 input", "Added patch noise"), 2)
            for k in keys
        ]
        cv2.imwrite(str(out / f"{band}_test_{zone}.png"), sheet(t, 4))


def color_view(root, out):
    """Quick F814W, F555W, F439W crop. Blue is the adopted V11 layer in every panel."""
    crop = np.s_[600:1160, 2150:2990]

    def read(path):
        with fits.open(path) as h:
            return fill(h["SCI" if "SCI" in h else 0].data.astype("f4"))[0][crop]

    v9 = root / "HST/V9_IC2163/recommended205"
    blue = read(root / "HST/V11_F439W/F439W_blue.fits")
    tiles = []
    for name, text in (
        (None, "V9 input"),
        ("graxpert_blend", "GraXpert normalized, blended"),
        ("graxpert_norm", "GraXpert normalized, everywhere"),
        ("multiscale_even", "Multiscale by WHT noise"),
    ):
        red, green = (
            read(v9 / f"{b}.fits" if name is None else out / f"{b}_{name}.fits")
            for b in ("F814W", "F555W")
        )
        rgb = np.dstack([0.8 * blue, green, 1.3 * red])
        light = np.maximum(rgb.mean(2), 1e-4)
        gain = np.arcsinh(2.2 * (light + 0.05)) / np.arcsinh(2.2 * 7) / light
        tiles.append(tile(rgb * gain[..., None], text, 1.25))
    cv2.imwrite(str(out / "color_patch.png"), sheet(tiles, 2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["trial", "save", "views", "color"])
    p.add_argument("inputs", nargs="+", type=Path, help="layers, or the project root for color")
    p.add_argument("--work", type=Path)
    p.add_argument("--graxpert", default=os.path.expanduser("~/tools/graxpert/run.sh"))
    p.add_argument("--out", type=Path)
    p.add_argument("--weight", type=Path, help="file with the WHT extension")
    p.add_argument("--prior", type=Path, nargs="*", default=[], help="older results")
    q = p.parse_args()
    cv2.setNumThreads(3)
    for path in q.inputs:
        if q.command == "color":
            color_view(path, q.out)
        elif q.command == "trial":
            trial(path, q.work, q.graxpert, q.weight, q.prior)
        elif q.command == "views":
            views(path.stem, q.work, q.out)
        else:
            save(path, q.work, q.graxpert, q.out, q.weight)


if __name__ == "__main__":
    main()
