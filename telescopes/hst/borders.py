"""Brightness steps along the borders of one camera inside a mosaic, and their repair."""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from telescopes.hst.combine import feather
from telescopes.hst.measure import confidence, read

D = np.arange(-48, 49)


def share(layers, rows, weight, inside):
    """Part of the mosaic weight that comes from the layers for which `inside(name)`."""
    pc = np.zeros_like(weight)
    for row in rows:
        if not inside(row["name"]):
            continue
        _, w, sl = read(layers / (row["name"] + ".fits"))
        c = confidence(w)
        pc[sl] += c * feather(c) / (row["noise"] ** 2)
    if np.max(pc - weight) > 0.001:
        raise ValueError("Inconsistent weights")
    return np.divide(pc, weight, out=np.zeros_like(pc), where=weight > 0).clip(0, 1)


def slices(pc, step=48):
    """Long, nearly horizontal or vertical border strips, half of them held out as tests."""
    domain = cv2.GaussianBlur(pc, (0, 0), 3) > 0.5
    for axis in (0, 1):
        m = domain if not axis else domain.T
        y, x = np.nonzero(m[:, :-1] != m[:, 1:])
        for sign in [-1, 1]:
            idx = (x > 60) & (x < m.shape[1] - 61) & (m[y, x] == (sign < 0))
            u, v = x[idx], y[idx]
            for t in np.unique(v // step):
                hit = v // step == t
                group = u[hit]
                for k in np.split(
                    np.argsort(group), np.flatnonzero(np.diff(np.sort(group)) > 6) + 1
                ):
                    xx, yy = group[k], v[hit][k]
                    if (
                        len(k) < int(step * 0.62)
                        or np.ptp(xx) > 0.45 * step
                        or len(np.unique(yy)) < len(k)
                    ):
                        continue
                    along = xx[:, None] + (sign < 0) + sign * np.arange(-48, 49)
                    cross = yy[:, None]
                    coords = (along, cross) if axis else (cross, along)
                    p = pc[coords]
                    if p[:, :35].mean() > 0.16 or p[:, -35:].mean() < 0.84:
                        continue
                    yield (
                        coords,
                        {
                            "axis": axis,
                            "sign": sign,
                            "x": int(np.mean(coords[1])),
                            "y": int(np.mean(coords[0])),
                            "test": bool(t % 2),
                        },
                    )


def metrics(a, pc, blocks):
    out = []
    residual = a - cv2.GaussianBlur(a, (0, 0), 1.65)
    for coords, tag in blocks:
        z = a[coords]
        p = pc[coords]
        h = residual[coords]

        # Group medians at four fixed distances. Slopes estimated within each side.
        def strips(m):
            return np.array(
                [np.nanmedian(m[:, 48 + j - 7 : 48 + j + 8]) for j in [-34, -16, 16, 34]]
            )

        def jump(level):
            a, b, c, d = level
            return c - b - (16 / 18) * (b - a + d - c)

        def mad(m):
            return np.nanmedian(abs(m - np.nanmedian(m)))

        left = mad(h[:, 7:40])
        right = mad(h[:, 57:90])
        values = {
            "step": float(jump(strips(z))),
            "near": float(np.nanmedian(z[:, 58:74]) - np.nanmedian(z[:, 23:39])),
            "response": float(jump(strips(p))),
            "ratio": float(right / left),
            "noise_in": float(right),
            "noise_out": float(left),
        }
        if np.isfinite(list(values.values())).all():
            out.append({**tag, **values})
    return out


def report(rows):
    result = {}
    for test in [False, True]:
        r = [v for v in rows if v["test"] == test]
        if not r:
            continue
        v = np.array(
            [
                [
                    z[k]
                    for k in [
                        "step",
                        "near",
                        "response",
                        "ratio",
                        "noise_in",
                        "noise_out",
                    ]
                ]
                for z in r
            ]
        )
        result["test" if test else "train"] = {
            "n": len(r),
            "step": float(np.median(v[:, 0])),
            "abs_step": float(np.median(abs(v[:, 0]))),
            "mean_abs": float(np.mean(abs(v[:, 0]))),
            "near": float(np.median(v[:, 1])),
            "ratio": float(np.median(v[:, 3])),
            "noise_in": float(np.median(v[:, 4])),
            "noise_out": float(np.median(v[:, 5])),
        }
    return result


def train(data):
    """Position and step of each border side, from the training strips."""
    faces = []
    for direction in (1, -1):
        for axis in (0, 1):
            region = [r for r in data if r["axis"] == axis and r["sign"] == direction]
            points = np.array([[r["x"], r["y"]] for r in region])
            slope, intercept = np.polyfit(points[:, 1 - axis], points[:, axis], 1)
            rows = [r for r in region if not r["test"]]
            step = np.array([r["step"] / r["response"] for r in rows])
            raw = np.array([r["near"] for r in rows])
            jump = float(np.median(step))
            fraction = float(np.mean(step * jump > 0))
            # Conservative shrinkage where the local gradient and the step disagree.
            gain = 0.65 if fraction >= 2 / 3 and jump * np.median(raw) > 0 else 0.0
            correction = -np.clip(
                gain * jump,
                -0.60 * np.median([r["noise_in"] + r["noise_out"] for r in rows]),
                0.60 * np.median([r["noise_in"] + r["noise_out"] for r in rows]),
            )
            faces.append(
                {
                    "axis": axis,
                    "sign": direction,
                    "slope": slope,
                    "intercept": intercept,
                    "lo": points[:, 1 - axis].min().item(),
                    "hi": points[:, 1 - axis].max().item(),
                    "train_step": jump,
                    "agreement": fraction,
                    "add": float(correction),
                }
            )
    return faces


def residuals(a, blocks, test):
    for coords, t in blocks:
        if t["test"] != test:
            continue
        z = a[coords]
        anchors = [np.nanmedian(z[:, 2:22]), np.nanmedian(z[:, 75:95])]
        yield np.nanmedian(z, axis=0) - np.interp(D, [-36.5, 36.5], anchors)


def correction(a, pc, blocks):
    """Local light to add along the borders."""
    faces = train(metrics(a, pc, blocks))
    change = np.zeros_like(a)
    # Locate the actual boundary, including departures from a straight line.
    domain = (cv2.GaussianBlur(pc, (0, 0), 3) > 0.5).astype("uint8")

    def dt(x):
        return cv2.distanceTransform(x, cv2.DIST_L2, 5)

    inside = dt(domain) - dt(1 - domain)
    y, x = np.nonzero(abs(inside) < 34)
    d = inside[y, x] - domain[y, x]
    corr = np.zeros(len(y))
    den = np.zeros(len(y))
    for face in faces:
        a1, s = face["axis"], face["sign"]
        group = [(co, t) for co, t in blocks if t["axis"] == a1 and t["sign"] == s]
        profiles = np.stack(list(residuals(a, group, False)))
        med = gaussian_filter1d(np.nanmedian(profiles, axis=0), 1.3)
        agree = np.mean(gaussian_filter1d(profiles, 1.8, axis=1) * med > 0, axis=0)
        bias = med * np.clip((agree - 0.45) * 2, 0, 0.90) * np.clip((32 - abs(D)) / 12, 0, 1)
        u, v = (y, x) if a1 else (x, y)
        distance = abs(u - face["slope"] * v - face["intercept"])
        beyond = np.maximum(face["lo"] - v, v - face["hi"])
        fade = np.clip((76 - beyond) / 52, 0, 1) * np.clip((52 - distance) / 15, 0, 1)
        corr -= np.interp(d, D, bias) * fade
        den += fade
    change[y, x] = corr / np.maximum(1, den)
    return change


def evaluate(a, pc, blocks):
    """Border quality on the held-out strips."""
    z = np.stack(list(residuals(a, blocks, True)))
    q = report(metrics(a, pc, blocks))["test"]
    q["inner"] = float(np.nanmedian(abs(z[:, abs(D) < 12])))
    return q
