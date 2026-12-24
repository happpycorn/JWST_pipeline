"""Contact sheets and illustrative palette for seven-filter component maps."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from PIL import Image, ImageDraw, ImageFont

from scripts.ic2163_grid import BANDS


def bitmap(a):
    return Image.fromarray(
        np.uint8(np.clip(np.nan_to_num(a) * 255 + 0.5, 0, 255))
    ).convert("RGB")


def board(d, name, title, panels, foot):
    out = Image.new("RGB", (1320, 1112), "#0c1018")
    draw = ImageDraw.Draw(out)

    def label(x, y, txt, size, col="#f0f3f8"):
        font = ImageFont.truetype("/mnt/c/Windows/Fonts/msjhbd.ttc", size)
        draw.text((x, y), txt, font=font, fill=col, anchor="lt")

    label(24, 18, title, 29)
    for i, (subtitle, im) in enumerate(panels):
        x = 24 + (i % 2) * 644
        y = 73 + (i // 2) * 335
        label(x, y, subtitle, 21, "#aecdee")
        out.paste(im.resize((628, 277), Image.Resampling.LANCZOS), (x, y + 33))
    label(24, 1076, foot, 18, "#bec6d5")
    out.save(d / (name + ".png"))


def color_fields(coef):
    # Two independent within-family mixes. RGB/Y sets chroma, a separate
    # scalar asinh transfer sets the displayed brightness.
    palette = np.array(
        [
            [0.09, 0.5, 1.6],
            [0.60, 0.83, 1.16],
            [1.1, 0.80, 0.62],
            [1.25, 0.28, 0.13],
            [1.5, 0.72, 0.14],
        ],
        "f4",
    )
    weights = coef * np.array([1.4, 1, 1, 0.075, 0.16], "f4")
    # For preview only, average chroma over roughly one PSF in faint regions.
    # Missing pixels never contribute and remain black in the display.
    cv2.setNumThreads(2)
    rgb = weights @ palette
    smooth = cv2.GaussianBlur(np.nan_to_num(rgb), (0, 0), 2.0)
    alpha = 1 / (1 + (np.sum(weights, axis=2, keepdims=True) / 1.4) ** 2)
    rgb = (1 - alpha) * rgb + alpha * smooth
    y = rgb @ np.array([0.2126, 0.7152, 0.0722], "f4")
    chroma = rgb / np.maximum(y[..., None], 1e-8)
    flux = coef @ np.array([1, 1, 1, 0.068, 0.068], "f4")
    chroma = 1 + (chroma - 1) * 0.9 * flux[..., None] / (flux[..., None] + 0.2)
    return flux, chroma


def render(flux, chroma):
    light = np.tanh(np.arcsinh(np.maximum(flux - 0.04, 0) * 1.76) / 3.85)
    # Fade saturation near white, preserving displayed luminance.
    light = np.minimum(1, light)[..., None]
    shift = (chroma - 1) * light
    scale = np.minimum(1, (1 - light) / np.maximum(shift.max(2, keepdims=True), 1e-7))
    return light + shift * scale


def color(coef):
    return bitmap(render(*color_fields(coef)))


def views(d):
    info = json.loads((d / "fit.json").read_text())
    keys = info["models"]["split5_reg"]["keys"]
    with fits.open(d / "split5_reg.fits") as h:
        c = np.stack([h[k].data for k in keys], 2)
        valid = h["FOOTPRINT"].data > 0

    def layer(z, top=None):
        if top is None:
            top = np.nanpercentile(z, 99.8)
        return bitmap(np.arcsinh(z / top * 18) / np.arcsinh(18))

    preview = color(c)
    preview.save(d / "palette.png")
    titles = [
        "HST   /   短波相對強",
        "HST   /   中間色",
        "HST   /   長波相對強",
        "MIRI   /   7.7、11.3 μm 相對強",
        "MIRI   /   15 μm 相對強",
    ]
    panels = [(t, layer(z)) for t, z in zip(titles, c.transpose(2, 0, 1))]
    panels.append(("五層試色   /   亮度與色彩分開計算", preview))
    board(
        d,
        "components",
        "IC 2163 + NGC 2207     /     HST  3 層    +    JWST 官方 I2D  2 層",
        panels,
        "共同解析度約 0.65″     ·     同一視野，各層獨立拉伸     ·     黑色可能是係數為零或無覆蓋，請參照 FITS 遮罩",
    )
    with fits.open(d / "split5.fits") as h:
        pairs = []
        for i in range(3):
            a = h[keys[i]].data
            top = np.nanpercentile(a, 99.8)
            pairs.extend(
                [
                    (titles[i] + "   /   原始解", layer(a, top)),
                    (titles[i] + "   /   正則化", layer(c[:, :, i], top)),
                ]
            )
    board(
        d,
        "compare",
        "HST     /     三層係數對雜訊的反應",
        pairs,
        "每列左右使用同一視野和拉伸。正則化會改變分配比例，兩版的 MIRI 層相同。",
    )
    with fits.open(d / "joint5.fits") as h:
        panels = []
        m = info["models"]["joint5"]
        for key, v in zip(m["keys"], m["basis"]):
            top = np.argsort(v)[-2:][::-1]
            panels.append(
                (key + "   /   " + "、".join(BANDS[j] for j in top), layer(h[key].data))
            )
    panels.append(("七個波段共同覆蓋", bitmap(valid)))
    board(
        d,
        "joint",
        "七波段聯合分解     /     五層盲解",
        panels,
        "標示每個模板在 MJy/sr 下係數最大的兩個濾鏡。各層獨立拉伸，序號不對應分組版。",
    )


if __name__ == "__main__":
    views(Path(sys.argv[1]))
