"""Display operations on linear light and color.

The first group works on channel-first RGB in FITS storage order, with the luminance
weights of the N159 recipe. Everything from LUMA on works on channel-last RGB with the
Rec. 709 weights: a hue made of a few lights, painted at fixed luminance.
"""

import numpy as np


def luminance(rgb):
    # Preserve the N159 display recipe's definition of Y.
    return 0.39 * rgb[0] + 0.43 * rgb[1] + 0.18 * rgb[2]


def recolor(y, rgb):
    """Borrow chromaticity, reducing saturation uniformly at the gamut boundary."""
    source = luminance(rgb)
    ratio = np.ones_like(rgb)
    np.divide(rgb, source, out=ratio, where=source > 1e-7)
    direction = ratio - 1
    strength = np.minimum(y, (1 - y) / np.maximum(direction.max(axis=0), 1e-7))
    return np.clip(y + strength * direction, 0, 1)


def screen(nebula, stars):
    return nebula + (1 - nebula) * stars


def nb_blend(broad, narrow, ratio=1.0, q=0.0, k=1.0, mask=None):
    """Add continuum-subtracted narrowband excess into linear broad or RGB data.

    Absorbed from Siril_Merge_Tool's NBRGBEngine._compute_core with NaN/footprint safety.
    Supports 2D single channel `(H, W)` or channel-first RGB `(3, H, W)` with scalar or
    3-element `ratio`. Pixels outside `mask` or non-finite in either input become NaN.

    Negative excess is set to 0 on purpose, so narrowband data only ever adds light. In empty
    sky this keeps only the positive half of the narrowband noise and lifts the background
    slightly. Do not use it where signed pixels must survive.
    """
    b = np.asarray(broad, dtype=np.float32)
    n = np.asarray(narrow, dtype=np.float32)
    if n.ndim != 2 or b.ndim not in (2, 3) or b.shape[-2:] != n.shape:
        raise ValueError(f"Expected broad (H,W) or (C,H,W) matching narrow (H,W), got {b.shape} and {n.shape}")
    if b.ndim == 2:
        valid = np.isfinite(b) & np.isfinite(n)
        if mask is not None:
            valid &= np.asarray(mask) > 0
        out = np.full(b.shape, np.nan, dtype=np.float32)
        if not valid.any():
            return out
        med_n = np.float32(np.median(n[valid]))
        med_b = np.float32(np.median(b[valid]))
        excess = np.maximum(np.float32(0.0), (n[valid] - med_n) - np.float32(q) * (b[valid] - med_b))
        out[valid] = b[valid] + np.float32(ratio * k) * excess
        return out
    ratios = [float(ratio)] * b.shape[0] if np.ndim(ratio) == 0 else [float(r) for r in ratio]
    if len(ratios) != b.shape[0]:
        raise ValueError(f"ratio length {len(ratios)} does not match channel count {b.shape[0]}")
    out = np.empty_like(b, dtype=np.float32)
    for c, r in enumerate(ratios):
        out[c] = nb_blend(b[c], n, ratio=r, q=q, k=k, mask=mask)
    return out


LUMA = np.array([0.2126, 0.7152, 0.0722])


def blur(a, sigma):
    """Gaussian blur in float32, mirrored at the edges."""
    import cv2

    return cv2.GaussianBlur(np.asarray(a, "f4"), (0, 0), sigma)


def linear(c, dtype=float):
    """Undo the sRGB curve."""
    c = np.asarray(c, dtype)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def srgb(z):
    """The sRGB curve."""
    return np.where(z <= 0.0031308, 12.92 * z, 1.055 * np.maximum(z, 1e-9) ** (1 / 2.4) - 0.055)


def smoothstep(t):
    """0 below 0, 1 above 1, smooth between."""
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def step(y, a, b):
    """smoothstep between a and b."""
    return smoothstep((y - a) / (b - a))


def up(a, shape):
    """Enlarge a plane to shape."""
    import cv2

    return cv2.resize(a.astype("f4"), shape[::-1], interpolation=cv2.INTER_LINEAR)


def shrink(z, size, times):
    import cv2

    return z if times == 1 else cv2.resize(z, size[::-1], interpolation=cv2.INTER_AREA)


def fine_hue(w, star, dust, colors, share=(0.55, 0.25, 0.20), brown=0.9, limit=0.8):
    """Hue at native resolution, so dust filaments and clusters keep their own color.

    w: star layers, then dust, at the resolution of the color layers.
    star, dust: native light. share: weight of the fine, middle and wide mixtures.
    brown: how far light lost to a dust lane turns toward the dust color. The same rule
    holds for every pixel. Returns chroma per unit luminance.
    """
    shape = star.shape
    base = up(w[:3].sum(0), shape)
    rs = star / np.maximum(base, 1e-3)
    lost = np.clip(
        np.log(np.maximum(blur(star, 24), 1e-3) / np.maximum(blur(star, 1.2), 1e-3)), 0, limit
    )
    warm = dust * (1 + brown * lost) + brown * lost * np.minimum(star, dust)
    rows = [up(z, shape) * rs for z in w[:3]] + [warm]
    total = sum(rows)
    grids = []
    for sigma in (1.3, 8.0, 56.0):
        q = 1 if sigma < 4 else 4 if sigma < 30 else 16
        size = (shape[0] // q, shape[1] // q)
        low = np.maximum(blur(shrink(total, size, q), sigma / q), 1e-3)
        grids.append([blur(shrink(z, size, q), sigma / q) / low for z in rows])
    c = linear(colors).astype("f4")
    c /= (c @ LUMA)[:, None]
    out = np.zeros((*shape, 3), "f4")
    for k in range(len(rows)):
        m = sum(
            s * (g[k] if g[k].shape == shape else up(g[k], shape)) for s, g in zip(share, grids)
        )
        out += m[..., None] * c[k].astype("f4")
    y = np.maximum(out @ LUMA.astype("f4"), 1e-3)
    return out / y[..., None] - 1


def paint(f, d, y, sky, ref, sat=1.05, ease=0.30):
    """Add chroma at fixed luminance, easing off in the dark, highlights and gamut edge.

    ease: light over sky, in units of ref, where the chroma of dark areas is complete.
    """
    v = srgb(f)
    k = sat * np.clip(np.maximum(y - sky, 0) / (ease * ref), 0, 1)
    k *= (1 + 0.2 * step(v, 0.1, 0.3) * (1 - step(v, 0.5, 0.8))) * (1 - 0.45 * step(v, 0.7, 1.0))
    d = d * k[..., None]
    room = np.minimum(1 / np.maximum(-d.min(2), 1e-6), (1 - f) / np.maximum(d.max(2) * f, 1e-6))
    d *= (1 / (1 + (1 / np.maximum(room, 1e-3)) ** 4) ** 0.25)[..., None]
    return np.clip(f[..., None] * (1 + d), 0, 1)


def calm(d, light, ref, share=0.7, low=0.10, high=0.40, sigma=45.0, n=8):
    """Move the hue of smooth faint areas toward the mean of their surroundings.

    The component fit is uncertain there and leaves blue and orange patches. Arms, and
    anything that stands out from its surroundings (galaxies, stars, dust filaments),
    keep their own hue and do not color the faint areas around them.
    """
    import cv2

    broad = blur(light, 20) / ref
    local = np.maximum(blur(light, 2.5) / ref - 1.15 * broad - 0.02, 0)
    level = broad + 6 * cv2.dilate(local.astype("f4"), np.ones((9, 9), "u1"))
    t = 1 - share * (1 - step(blur(level, 3), low, high)).astype("f4")
    size = (d.shape[1] // n, d.shape[0] // n)

    def small(a):
        return cv2.resize(a, size, interpolation=cv2.INTER_AREA)

    use = small(1 - t) + 1e-3
    mass = blur(use, sigma / n)
    for k in range(3):
        wide = blur(small(d[..., k] * (1 - t)) + 1e-3 * small(d[..., k]), sigma / n) / mass
        d[..., k] = t * d[..., k] + (1 - t) * up(wide.astype("f4"), t.shape)
    return d
