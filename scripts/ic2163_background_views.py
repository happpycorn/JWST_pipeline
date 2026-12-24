"""Matched display-only cuts for the IC 2163 detector-background audit."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.ic2163_background import BANDS, load, smooth


def text(im, x, y, txt, size=19, fill="#d9e5f6"):
    font = ImageFont.truetype("/mnt/c/Windows/Fonts/msjhbd.ttc", size)
    ImageDraw.Draw(im).text((x, y), txt, font=font, fill=fill, anchor="lt")


def mono(z):
    return Image.fromarray(
        np.uint8(np.clip(np.nan_to_num(z) * 255 + 0.5, 0, 255))
    ).convert("RGB")


def boards(d, out):
    cv2.setNumThreads(2)
    j = json.loads((out / "comparison.json").read_text())
    stripes = Image.new("RGB", (1150, 802), "#0b1017")
    sky = Image.new("RGB", (1454, 1306), "#0b1017")
    text(stripes, 20, 15, "IC 2163 + NGC 2207     /     MIRI  欄方向殘留條紋", 25)
    text(
        sky,
        20,
        16,
        "MIRI    /    大尺度背景檢查     ·     同列同拉伸，每張只減一個常數",
        26,
    )
    for col, name in enumerate(["V2", "欄修正試驗", "官方 I2D"]):
        text(stripes, 139 + col * 337, 59, name, 22, "#95cde5")
        text(sky, 20 + col * 476, 63, name, 22, "#95cde5")
    for i, b in enumerate(BANDS):
        y = 97 + 213 * i
        text(stripes, 15, y + 46, b, 20)
        text(stripes, 15, y + 88, "±" + format([0.025, 0.10, 0.05][i], ".3f"), 16)
        text(stripes, 15, y + 115, "MJy/sr", 16)
        for col, k in enumerate(["v2", "trial", "official"]):
            s = j[b][k]
            x = 139 + col * 337
            # Matched display cuts. The correlation uses the full outer mask.
            crop = np.s_[184:438, 765:1169]
            region = load(d, b, k)[crop]
            common = np.isfinite(load(d, b, "v2")[crop]) & np.isfinite(
                load(d, b, "official")[crop]
            )
            f = (smooth(region, common, 1.3) - smooth(region, common, 9))[
                40:-40, 40:-40
            ]
            valid = np.isfinite(f)

            def avg(a):
                return cv2.blur(a.astype("f4"), (1, 9))

            wt = avg(valid)
            z = np.where(wt > 0.28, avg(np.nan_to_num(f)) / np.maximum(wt, 0.28), 0)
            lim = [0.025, 0.10, 0.05][i]
            stripes.paste(mono(0.5 + 0.5 * z / lim), (x, y))
            text(
                stripes,
                x,
                y + 180,
                "沿欄相關    " + format(s["stripes"]["vertical"]["rho"], ".3f"),
                17,
            )
            a = load(d, b, k)
            common = np.isfinite(load(d, b, "v2")) & np.isfinite(load(d, b, "official"))
            g = smooth(a, common, 4)
            center = 0.5 * (s["sky"]["upper"] + s["sky"]["lower"])
            stretched = 0.42 + 0.29 * np.arcsinh((g - center) / [0.22, 0.69, 0.40][i])
            roi = np.s_[100:1990, 425:2880]
            tile = mono(stretched[roi]).resize((460, 354), Image.Resampling.LANCZOS)
            x0 = 20 + 476 * col
            y0 = 98 + 392 * i
            sky.paste(tile, (x0, y0))
            label = b + "     兩側差  " + format(s["sky"]["delta"], ".3f") + "  MJy/sr"
            text(sky, x0, y0 + 360, label, 18)
    text(
        stripes,
        18,
        748,
        "左上外圍同一區域，移除平滑結構，沿欄平均 9 像素。數值另取兩側去星取樣區，未作這項平均。",
        17,
    )
    text(
        stripes,
        18,
        776,
        "同列共用顯示範圍。局部亮點為場內天體，灰色為零或缺少足夠樣本。",
        16,
    )
    text(
        sky,
        20,
        1277,
        "畫面接近探測器方向。兩側差取左上與右下背景方格的中位數差，單位 MJy/sr。",
        17,
    )
    stripes.save(out / "stripes.png")
    sky.save(out / "sky.png")


if __name__ == "__main__":
    boards(*map(Path, sys.argv[1:]))
