"""Turn linear STAR and DUST light into a display luminance.

`chain` follows the order of N159: GHS, broad highlight compression, local histogram,
dark clouds, fine detail. Steps after GHS work on display values, sRGB encoded from 0
to 1. All lengths are in full-resolution pixels and `scale` is the size of a working
pixel. Bright compact sources are taken out first and screened back at the end, so they
cannot pull on their surroundings. The functions before it shape the linear light:
fine detail, grain, the faint end and the brightest knots.

Toolkit.tone holds the other chain, used on L483, which works on three color channels.
"""

import cv2
import numpy as np

from Toolkit import color
from Toolkit.tone import ghs, merge

SETTINGS = {
    # nuclei: compact but part of a galaxy, so never treated as stars. x, y, radius.
    "split": {"core": 2.0, "ring": 9.0, "ratio": 1.6, "least": 1.2, "grow": 7.0, "nuclei": []},
    "balance": {
        "knee": 4.0,
        "power": 0.34,
        "smooth": 8.0,
        "reveal": 0.65,
        "width": 24.0,
        "deepen": 0.4,
        "dim": 0.0,
    },
    "ghs": {"b": -0.725, "slope": 4.14, "sym": 0.088, "black": 0.0, "white": 50.0},
    "hdr": {"levels": [6, 7], "knee": 0.66, "soft": 0.05, "amount": 0.16},
    "lhe": {"radius": 300.0, "limit": 1.8, "blend": 0.12, "dark": 0.20, "bins": 128},
    "clouds": {
        "radii": [12, 36, 90, 170],
        "weights": [0.35, 0.6, 0.5, 0.5],
        "limit": 0.09,
        "gain": 1.0,
        "clear": 14.0,
        "dark": 0.12,
        "star": 0.7,
    },
    "detail": {"gains": [0.1, 0.35, 0.35, 0.2], "limit": 0.065, "noise": 0.012, "dark": 0.20},
    "finish": {
        "contrast": 0.5,
        "pivot": 0.38,
        "toe": 0.6,
        "ease": 0.025,
        "gamma": 0.97,
        "top": 0.985,
    },
}


def settings(**changes):
    """SETTINGS with some values replaced, by group. Unknown names are an error."""
    return merge(SETTINGS, changes)


# --- linear light -------------------------------------------------------------


def detail(a, width, floor, goal, pixel, top=6.0):
    """Native light over the same light at the resolution `goal`. Gaps give 1.

    width and goal are FWHM and pixel is the pixel side, all in arcsec.
    """
    ok = np.isfinite(a)
    sigma = np.sqrt(goal**2 - width**2) / 2.355 / pixel
    mass = color.blur(ok, sigma)
    soft = color.blur(np.where(ok, a, 0), sigma) / np.maximum(mass, 0.05)
    ratio = (np.where(ok, a, soft) + floor) / np.maximum(soft + floor, 0.3 * floor)
    return np.clip(np.where(mass > 0.3, ratio, 1), 0.05, top).astype("f4")


def grained(a, grain, keep):
    """Denoised plane plus a share of its removed grain. Thin exposures, such as chip gaps, return
    less of it, so their coarser grain does not draw the outline of the mosaic."""
    g = grain
    local = np.sqrt(color.blur(np.minimum(g**2, np.percentile(g**2, 99)), 12))
    usual = np.median(local[local > 0.2 * np.percentile(local, 90)])
    return a + keep * g * np.minimum(1, usual / np.maximum(local, 1e-9))


def cells(a, n=8):
    """Median of n x n blocks, so stars and grain do not count."""
    h, w = a.shape[0] // n, a.shape[1] // n
    return np.nanmedian(a[: h * n, : w * n].reshape(h, n, w, n).swapaxes(1, 2).reshape(h, w, -1), 2)


def stack(parts, wide=12.0):
    """Sum of images. Their fine part is weighted by local noise, as in any deep stack."""
    if len(parts) == 1:
        return parts[0]
    broad = [color.blur(a, wide) for a in parts]
    fine = [a - b for a, b in zip(parts, broad)]
    share = [np.median(np.abs(b)) for b in broad]  # Light of each band, for the scale.
    total = sum(share)
    fine = [f * total / s for f, s in zip(fine, share)]
    weight = []
    for f in fine:
        grain = f - color.blur(f, 1.5)
        cap = 9 * color.blur(np.minimum(grain**2, np.percentile(grain**2, 90)), 20)
        weight.append(1 / np.maximum(color.blur(np.minimum(grain**2, cap), 20), 1e-9))
    return (sum(broad) + sum(w * f for w, f in zip(weight, fine)) / sum(weight)).astype("f4")


def soften(a, amount, sigma=1.6):
    """Turn down the pixel grain with a plain Gaussian. Anything that stands out over
    several pixels (stars, clusters, thin dust) is left alone."""
    fine = a - color.blur(a, sigma)
    noise = np.sqrt(color.blur(np.minimum(fine**2, np.percentile(fine**2, 97)), 20))
    found = color.blur(a, 1.2) - color.blur(a, 5)
    spread = 1.5 * np.sqrt(color.blur(np.minimum(found**2, np.percentile(found**2, 95)), 40))
    real = (found > np.maximum(2.5 * spread, 0.3 * noise)).astype("f4")
    real = np.clip(1.5 * color.blur(cv2.dilate(real, np.ones((5, 5), "u1")), 1.5), 0, 1)
    return a - amount * (1 - real) * fine


def faint(light, planes, ref, low=0.10, high=0.45, soft=0.0):
    """Replace the faint end of `light` with a signed sum of the measured bands.

    The component fit allows no negative light, so near the sky it turns noise into
    patches with black between them. The bands themselves fade smoothly. Their weights
    come from the range where both are good (low to 1.5 high, in units of ref) and their
    zero is the darkest wide area. Returns the new light and the weights.
    """
    small = [color.blur(cells(a).astype("f4"), 4) for a in planes]
    zero = [float(np.percentile(a, 2)) for a in small]
    goal = color.blur(cells(light).astype("f4"), 4) / ref
    use = (goal > low) & (goal < 1.5 * high)
    x = np.stack([(a - z)[use] for a, z in zip(small, zero)], 1)
    gain = np.linalg.lstsq(x, goal[use], rcond=None)[0]
    if (gain < 0).any():  # Two similar bands can trade light. Then use their plain sum.
        x = x.sum(1)
        gain = np.full(len(planes), float(x @ goal[use] / (x @ x)))
    parts = [(g * (a - z)).astype("f4") for g, a, z in zip(gain, planes, zero)]
    signed = stack(parts)
    if soft:
        signed = soften(signed, soft)
    # Compact sources keep their own light, also where their surroundings are dark.
    t = color.step(np.maximum(color.blur(signed, 12), 0.5 * color.blur(light, 3) / ref), low, high)
    return t * light + (1 - t) * signed * ref, [zero, [float(g) for g in gain]]


def wisps(dust, ref, gain, knee=0.05):
    """Brighten faint dust, by 1 + gain at zero light and by nothing on the arms."""
    level = np.maximum(color.blur(dust, 4), 0) / ref
    return dust * (1 + gain * np.exp(-level / knee))


def halo(star, ref, gain, knee=0.10, sigma=16.0):
    """Slow the fade of the outer starlight. Only the broad level is raised, so grain
    keeps its size, and the sky itself stays where it is."""
    level = np.maximum(color.blur(np.clip(star / ref, -0.2, 0.6), sigma), 0)
    return star + ref * level * gain * np.exp(-level / knee)


def tame(dust, knee=6.0, power=0.75, sigma=14.0):
    """Lower only the broad light of the brightest dust knots, so their inside shows."""
    base = np.maximum(color.blur(dust, sigma), 1e-3)
    return dust * (1 + (base / knee) ** 2) ** (-power / 2)


def plain(y, sky, ref, p):
    """Point curves of the tone chain alone: GHS and finish."""
    z = np.maximum(ghs(np.maximum(y - sky, 0) / ref, **p["ghs"]), 0)
    return np.clip(finish(z, p["finish"]), 0, 1)


def dimmer(image, power=1.2):
    """Darker 16-bit variant: a power curve on brightness, the same factor on R, G and B."""
    out = np.empty_like(image)
    for j in range(0, len(image), 256):
        z = color.linear(image[j : j + 256] / 65535)
        y = np.maximum(z @ color.LUMA, 1e-7)
        z *= (color.linear(color.srgb(y) ** power) / y)[..., None]
        out[j : j + 256] = np.uint16(np.clip(color.srgb(z), 0, 1) * 65535 + 0.5)
    return out


# --- display luminance --------------------------------------------------------


def blur(a, sigma):
    """Gaussian blur. Wide kernels run on a reduced image."""
    n = 1 if sigma <= 6 else 2 ** int(np.log2(sigma / 3))
    if n == 1:
        return cv2.GaussianBlur(a, (0, 0), max(sigma, 0.05), borderType=cv2.BORDER_REFLECT_101)
    h, w = a.shape
    pad = cv2.copyMakeBorder(a, 0, -h % n, 0, -w % n, cv2.BORDER_REFLECT_101)
    small = cv2.resize(pad, None, fx=1 / n, fy=1 / n, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / n, borderType=cv2.BORDER_REFLECT_101)
    return cv2.resize(small, pad.shape[::-1], interpolation=cv2.INTER_CUBIC)[:h, :w]


def spline(levels):
    """Gaussian width equal to that many passes of the B3 wavelet smoothing."""
    return float(np.sqrt((4.0**levels - 1) / 3))


def split(y, p, scale=1.0):
    """Separate compact bright sources. Returns the soft mask and the filled image."""
    s = 1 / scale
    ring = blur(y, p["ring"] * s)
    hot = (blur(y, p["core"] * s) > p["ratio"] * ring) & (y > p["least"])
    n = 2 * int(np.ceil(p["grow"] * s)) + 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    hot = cv2.dilate(hot.astype("u1"), disk).astype("f4")
    for x, row, r in p["nuclei"]:
        cv2.circle(hot, (round(x * s), round(row * s)), round(r * s), 0.0, -1)
    keep = 1 - hot
    fill, width = np.zeros_like(y), p["ring"] * s
    seen = np.zeros_like(y)
    for k in (1, 2, 4, 8, 16):
        mass = blur(keep, k * width)
        value = blur(y * keep, k * width) / np.maximum(mass, 1e-3)
        use = (1 - seen) * np.clip(mass / 0.25, 0, 1)
        fill += use * value
        seen += use
    fill = np.where(seen > 1e-3, fill / np.maximum(seen, 1e-3), y)
    mask = np.clip(blur(hot, 1.5 * s), 0, 1)
    return mask, np.minimum(y, y + mask * (fill - y))


def troughs(a, radii, weights, scale=1.0):
    """Depth of places darker than both sides, so the edge of an arm gives nothing."""
    h, w = a.shape
    field = np.zeros_like(a)
    for radius, weight in zip(radii, weights):
        r = radius / scale
        n = 1 if r < 12 else 2 ** int(np.log2(r / 6))
        small = a if n == 1 else cv2.resize(a, (w // n, h // n), interpolation=cv2.INTER_AREA)
        r /= n
        small = blur(small, 0.21 * r)
        m = int(np.ceil(r)) + 1
        p = cv2.copyMakeBorder(small, m, m, m, m, cv2.BORDER_REFLECT_101)
        total = 0.0
        for angle in np.arange(6) * np.pi / 6:
            u, v = round(r * np.cos(angle)), round(r * np.sin(angle))
            H, W = small.shape
            left = p[m - v : m - v + H, m - u : m - u + W]
            right = p[m + v : m + v + H, m + u : m + u + W]
            x = 0.5 * (left + right - np.hypot(left - right, 0.0025)) - small
            total = total + 0.5 * (x + np.hypot(x, 0.0015)) - 0.0003
        depth = np.maximum(total / 6, 0).astype("f4")
        field += weight * (
            depth if n == 1 else cv2.resize(depth, (w, h), interpolation=cv2.INTER_CUBIC)
        )
    return np.maximum(field, 0)


def balance(star, dust, p, lane, scale=1.0):
    """Ease bright starlight toward the dust, and optionally let lanes deepen it.

    `reveal` shows the dust filaments that a bulge outshines, as a signed contrast
    around their own local mean, so the bulge keeps its brightness.
    """
    level = np.maximum(blur(star, p["smooth"] / scale), 0) / p["knee"]
    if p["reveal"]:
        near = blur(dust, 1.2 / scale)
        wide = blur(near, p["width"] / scale)
        contrast = np.tanh((near - wide) / np.maximum(wide, 0.02))
        star = star * (1 + p["reveal"] * contrast * level**2 / (1 + level**2))
        del near, wide, contrast
    star = star * (1 + level**2) ** (-p["power"] / 2)
    if lane is not None:
        cut = np.tanh(lane / 0.1)
        star = star * np.exp(-p["deepen"] * cut)
        dust = dust * (1 - p["dim"] * cut)
    return star, dust


def hdr(v, p, scale=1.0):
    """Bend only the broad light above the knee. Structure below that size stays."""
    out = v.copy()
    for level in p["levels"]:
        b = blur(v, spline(level) / scale)
        bend = p["soft"] * np.logaddexp(0, (b - p["knee"]) / p["soft"])
        # Weight by the pixel itself, so darker places beside a nucleus are not pulled down.
        here = np.clip((v - 0.75 * p["knee"]) / (0.25 * p["knee"]), 0, 1)
        out -= p["amount"] / len(p["levels"]) * bend * here * here * (3 - 2 * here)
    return out.astype("f4")


def lhe(v, p, scale=1.0):
    """Clipped local histogram in a smooth round window, without tiles."""
    h, w = v.shape
    bins = p["bins"]
    cell = max(int(p["radius"] / scale / 12), 1)
    gh, gw = -(-h // cell), -(-w // cell)
    k = np.minimum((np.clip(v, 0, 1) * bins).astype("i4"), bins - 1)
    row = (np.arange(h) // cell)[:, None] * gw + np.arange(w)[None] // cell
    count = np.bincount((row * bins + k).ravel(), minlength=gh * gw * bins)
    cube = count.reshape(gh, gw, bins).astype("f4")
    del k, row, count
    # A disk of this radius has the same spread as a Gaussian of half the radius.
    sigma = 0.5 * p["radius"] / scale / cell
    for i in range(bins):
        cube[..., i] = cv2.GaussianBlur(
            cube[..., i], (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101
        )
    cube /= cube.sum(2, keepdims=True)
    cube = np.minimum(cube, p["limit"] / bins)
    cube += (1 - cube.sum(2, keepdims=True)) / bins
    edges = np.concatenate([np.zeros((gh, gw, 1), "f4"), np.cumsum(cube, 2)], 2)
    out = np.empty_like(v)
    gx = (np.arange(w, dtype="f4") + 0.5) / cell - 0.5
    x = np.broadcast_to(gx, (256, w))
    for j in range(0, h, 256):
        part = np.clip(v[j : j + 256], 0, 1) * bins
        n = len(part)
        gy = (np.arange(j, j + n, dtype="f4") + 0.5) / cell - 0.5
        y = np.clip(gy, 0, gh - 1)
        y0 = np.minimum(y.astype(int), max(gh - 2, 0))
        t = (y - y0)[:, None]
        xx = np.clip(x[:n], 0, gw - 1)
        x0 = np.minimum(xx.astype(int), max(gw - 2, 0))
        u = xx - x0
        b0 = np.minimum(part.astype(int), bins - 1)
        g = part - b0
        total = 0
        for dy, wy in ((0, 1 - t), (1, t)):
            for dx, wx in ((0, 1 - u), (1, u)):
                a = np.minimum(y0[:, None] + dy, gh - 1), np.minimum(x0 + dx, gw - 1)
                total = total + wy * wx * (
                    (1 - g) * edges[a[0], a[1], b0] + g * edges[a[0], a[1], b0 + 1]
                )
        out[j : j + n] = total
    change = out - v
    change -= blur(change, p["radius"] / scale)  # keep the broad layering
    return v + p["blend"] * change * guard(v, p["dark"], scale)


def guard(v, dark, scale=1.0):
    """Close to 0 on the sky and 1 on the galaxies."""
    b = np.maximum(blur(v, 6 / scale), 0) ** 2
    return b / (b + dark**2)


def clouds(v, vstar, p, scale=1.0, far=1.0):
    """Darken troughs. `star` sets how much of the depth is read from starlight alone."""
    depth = np.zeros_like(v)
    for part, share in ((vstar, p["star"]), (v, 1 - p["star"])):
        if share:
            depth += share * troughs(part, p["radii"], p["weights"], scale)
    cut = far * p["limit"] * np.tanh(p["gain"] * depth / p["limit"])
    return v - cut * guard(v, p["dark"], scale)


def fine(v, p, scale=1.0):
    """Lift wavelet planes of 2, 4, 8 and 16 pixels where they stand above noise."""
    out, last, before = v.copy(), blur(v, spline(1) / scale), spline(1)
    for j, gain in enumerate(p["gains"]):
        width = spline(j + 2)
        smooth = blur(last, np.sqrt(width**2 - before**2) / scale)
        q = last - smooth
        power = blur(q * q, 1.6 * 2 ** (j + 1) / scale)
        trust = power / (power + p["noise"] ** 2)
        out += gain * p["limit"] * np.tanh(q / p["limit"]) * trust * guard(v, p["dark"], scale)
        last, before = smooth, width
    return out


def finish(v, p):
    """Gentle S-curve around the disk level, quiet sky and soft shoulder, then brightness."""
    v = v + p["contrast"] * np.clip(v, 0, 1) * np.clip(1 - v, 0, 1) * (v - p["pivot"])
    v = np.where(v < 0.004, 0.004 * np.exp(np.minimum(v - 0.004, 0) / 0.004), v)
    v = v * (1 - p["toe"] * np.exp(-v / p["ease"]))
    k = 0.90
    room = p["top"] - k
    v = np.where(v > k, k + room * np.tanh((v - k) / room), v)
    return (np.maximum(v, 0) ** p["gamma"]).astype("f4")


def chain(star, dust, sky, ref, params, stars=None, scale=1.0):
    """Display luminance (sRGB encoded) from linear planes.

    With `stars`, star and dust must be starless and `stars` is the linear light to
    screen back. Without it a simple internal split is used.
    """
    p = params
    star, dust = (np.maximum(np.nan_to_num(a), 0).astype("f4") / ref for a in (star, dust))
    if stars is None:
        whole = star + dust
        _, rest = split(whole, p["split"], scale)
        share = rest / np.maximum(whole, 1e-6)
        stars = whole - rest
        star, dust = star * share, dust * share
        del whole, rest, share
    else:
        stars = np.maximum(np.nan_to_num(stars), 0).astype("f4") / ref
    base = sky / ref

    def view(a):
        return np.maximum(ghs(np.maximum(a - base, 0), **p["ghs"]), 0)

    first = view(star + dust)
    # Sources pass the same point curves, so they keep their step above the background.
    low = finish(first, p["finish"])
    glow = finish(view(star + dust + stars), p["finish"]) - low
    glow = np.clip(glow / np.maximum(1 - low, 0.02), 0, 1)
    del stars, low

    c = p["clouds"]
    # Bright stars leave small rings in the layers. Those are not dust.
    far = 1 - np.clip(4 * blur(np.clip((glow - 0.5) / 0.2, 0, 1), c["clear"] / scale), 0, 1)
    lane = None
    if p["balance"]["deepen"] or p["balance"]["dim"]:
        lane = troughs(view(star), c["radii"], c["weights"], scale)
        lane *= far * guard(first, c["dark"], scale)
    star, dust = balance(star, dust, p["balance"], lane, scale)
    v = view(star + dust)
    vstar = view(star)
    del star, dust, lane, first
    v = hdr(v, p["hdr"], scale)
    v = lhe(v, p["lhe"], scale)
    v = clouds(v, vstar, c, scale, far)
    v = fine(v, p["detail"], scale)
    v = finish(v, p["finish"])
    v = 1 - (1 - v) * (1 - glow)
    return v.astype("f4")
