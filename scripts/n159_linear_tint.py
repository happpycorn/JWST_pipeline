"""N159. Adapt the L green-to-warm balance to signed, unstretched RGB."""

import argparse
import shutil
from pathlib import Path

import numpy as np
from astropy.io import fits

SKY = "N159_Nebula_RGB.fits"
STAR = "N159_Stars_V4_RGB.fits"
NEW = "N159_Nebula_L_RGB.fits"
SUM = "N159_Combined_L_RGB.fits"
H, W = 11616, 10400


def luminance(rgb):
    r, g, b = rgb
    return 0.39 * r + 0.43 * g + 0.18 * b


def tint(rgb):
    """Pointwise transformation homogeneous in exposure. No black or white point."""
    r, g, b = rgb.astype(np.float64, copy=False)
    y = luminance((r, g, b))
    x = r - b
    c = g - 0.5 * (r + b)
    soft = 0.026 * (0.39 * np.abs(r) + 0.43 * np.abs(g) + 0.18 * np.abs(b))
    u = np.maximum(c - 0.27 * (np.hypot(x, soft) - soft), 0.0)
    x += 1.02 * np.divide(u * u, np.hypot(u, soft), out=np.zeros_like(u), where=u > 0)
    limit = 0.126 * np.maximum(x, 0) + 0.044 * np.maximum(-x, 0)
    d = c - limit
    c -= 0.5 * (d + np.hypot(d, 0.22 * limit))
    mid = y - 0.105 * x - 0.43 * c
    result = np.stack([mid + 0.5 * x, mid + c, mid - 0.5 * x])
    # Soften extreme chroma near zero, using the source lower bound if signed.
    room = y - np.minimum(0.0, np.minimum(np.minimum(r, g), b))
    span = y - result.min(axis=0)
    edge = (span > 0.98 * room) & (span > 0)
    a = room[edge]
    extra = span[edge] - 0.98 * a
    factor = (0.98 * a + 0.02 * a * extra / np.hypot(0.02 * a, extra)) / span[edge]
    result[:, edge] = y[edge] + (result[:, edge] - y[edge]) * factor
    return result.astype(np.float32)


def save(out, name, hdr, data, notes):
    h = hdr.copy()
    for k in ["CHECKSUM", "DATASUM", "HISTORY"]:
        h.remove(k, remove_all=True, ignore_missing=True)
    h["LAYER"] = Path(name).stem
    h["STRETCH"] = "NONE"
    h["HISTORY"] = "N159, Q crop. Relative working RGB only. Not for photometry."
    h["HISTORY"] = "L-inspired nonlinear chroma balance on unstretched nebula."
    h["HISTORY"] = "Y=0.39R+0.43G+0.18B preserved on nebula. No gamma or clipping."
    for note in notes:
        h["HISTORY"] = note
    path = out / name
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".part")
    fits.writeto(tmp, data, h, checksum=True, overwrite=True)
    tmp.replace(path)
    print("Saved", path, flush=True)


def render(src, out):
    out.mkdir(parents=True, exist_ok=True)
    with (
        fits.open(src / SKY, memmap=True) as f,
        fits.open(src / STAR, memmap=True) as s,
    ):
        original, stars = f[0].data, s[0].data
        assert original.shape == stars.shape == (3, H, W)
        new = np.empty((3, H, W), dtype=">f4")
        for i in range(0, H, 128):
            sl = np.s_[:, i : i + 128]
            new[sl] = tint(original[sl])
            if i % 2048 == 0:
                print("Row", i, flush=True)
        save(
            out,
            NEW,
            f[0].header,
            new,
            [
                "Source 27_N159_linear/N159_Nebula_RGB.fits.",
                "Pre-stretch RGB, background and spike corrections retained.",
                "No spatial colour masks, wavelets or separate channel stretches.",
            ],
        )
        for i in range(0, H, 256):
            sl = np.s_[:, i : i + 256]
            np.add(new[sl], stars[sl], out=new[sl])
        save(
            out,
            SUM,
            f[0].header,
            new,
            ["Direct sum of N159_Nebula_L_RGB and unchanged N159_Stars_V4_RGB."],
        )


def verify(src, out):
    report = []

    def log(msg):
        print(msg, flush=True)
        report.append(msg)

    with (
        fits.open(src / SKY, memmap=True) as orig,
        fits.open(src / STAR, memmap=True) as sf,
    ):
        h = orig[0].header

        def read(name):
            with fits.open(out / name, memmap=False) as hd:
                hd.verify("exception")
                p = hd[0]
                a = p.data
                assert p.verify_checksum() == p.verify_datasum() == 1
                assert (
                    a.shape == (3, H, W)
                    and a.dtype == np.dtype(">f4")
                    and np.isfinite(a).all()
                )
                for k in (
                    "BITPIX",
                    "COLORSPC",
                    "STRETCH",
                    "ROWORDER",
                    "CRPIX1",
                    "CRPIX2",
                    "CRVAL1",
                    "CRVAL2",
                    "CD1_1",
                    "CD1_2",
                    "CD2_1",
                    "CD2_2",
                    "CTYPE1",
                    "CTYPE2",
                    "RADESYS",
                ):
                    assert h[k] == p.header[k]
                log(
                    f"{name} float32 10400x11616. FITS checksum, datasum, WCS and finite data OK."
                )
                return a

        star = read(STAR)
        for i in range(3):
            assert np.array_equal(star[i], sf[0].data[i])
        del star
        log("All star samples identical to 27_N159_linear.")
        sky = read(NEW)
        old = orig[0].data

        def count(a):
            return int(np.count_nonzero(a[1] > np.maximum(a[0], a[2])))

        maximum = 0
        rel = 0
        before = after = 0
        new_neg = 0
        for i in range(0, H, 128):
            sl = np.s_[:, i : i + 128]
            a = old[sl].astype("d")
            b = sky[sl].astype("d")
            y0 = luminance(a)
            y1 = luminance(b)
            diff = np.abs(y0 - y1)
            maximum = max(maximum, diff.max())
            rel = max(rel, (diff / np.maximum(luminance(np.abs(b)), 1e-30)).max())
            before += count(a)
            after += count(b)
            new_neg += int(np.count_nonzero((a.min(axis=0) >= 0) & (b.min(axis=0) < 0)))
        log(
            f"Y=0.39R+0.43G+0.18B. Maximum absolute Y error {maximum:.6g}. Max error / weighted absolute RGB {rel:.6g}."
        )
        log(f"Originally nonnegative pixels becoming negative: {new_neg}")
        log(f"Full nebula G>max(R,B): {before}/{W * H} -> {after}/{W * H}.")
        for name, x, y in [
            ("left dust", 1630, 4620),
            ("central", 3800, 4310),
            ("upper", 5880, 1570),
        ]:
            q = np.s_[:, H - y - 1060 : H - y, x : x + 1840]
            n = 1840 * 1060
            log(
                f"{name}, G>max(R,B): {100 * count(old[q]) / n:.4f}% -> {100 * count(sky[q]) / n:.4f}%."
            )
        assert rel < 6e-8 and new_neg == 0 and after == 0
        total = read(SUM)
        for i in range(0, H, 128):
            sl = np.s_[:, i : i + 128]
            summed = np.add(sky[sl], sf[0].data[sl], dtype=np.float32)
            assert np.array_equal(total[sl], summed)
        log("All 3 RGB planes exactly match the float32 sum.")
        (out / "validation.txt").write_text("\n".join(report) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    src = args.root / "27_N159_linear"
    out = args.out or args.root / "28_N159_linear_L"
    if not args.verify_only:
        out.mkdir(parents=True, exist_ok=True)
        if any((out / k).exists() for k in [NEW, SUM, STAR]):
            raise FileExistsError(out)
        render(src, out)
        shutil.copyfile(src / STAR, out / STAR)
    verify(src, out)
