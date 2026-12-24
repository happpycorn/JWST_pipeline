"""Matched V3 and V4 MIRI background cuts and locations of the measurements."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image, ImageDraw

from scripts.ic2163_background import BANDS, load, mapping, remap, smooth
from scripts.ic2163_background_views import mono, text


def boards(grid, dest):
    qa = dest / "QA"
    rec = json.loads((qa / "measurements.json").read_text())
    mask, hdr = fits.getdata(qa / "sky_mask.fits", header=True)
    ref = WCS(hdr)
    board = Image.new("RGB", (1160, 1392), "#101721")
    text(board, 20, 18, "IC 2163 + NGC 2207     /     MIRI   背景平整度", 28)
    text(board, 20, 67, "V3   去條紋後，顯示時減去單一常數", 21, "#9ed2ec")
    text(board, 590, 67, "V4   去條紋後，扣掉外圍天空擬合的斜面", 21, "#9ed2ec")
    for i, b in enumerate(BANDS):
        m = rec["bands"][b]
        a, w = fits.getdata(dest / f"{b}_flat.fits", header=True)
        flat = remap(
            a.astype("f4"), mapping(ref, WCS(w), *[slice(0, n) for n in mask.shape])
        )
        before = load(grid, b, "trial") - m["plane_sx_sy_per_1k_level_at_1500_1050"][2]
        valid = np.isfinite(flat) & np.isfinite(before)
        row = 108 + 412 * i
        for k, z in enumerate([before, flat]):
            view = smooth(z, valid, 6)
            stretch = 0.40 + 0.32 * np.arcsinh(view / [0.105, 0.31, 0.235][i])
            tile = mono(np.where(valid, stretch, np.nan)[:, 350:]).resize(
                (550, 436), Image.Resampling.LANCZOS
            )
            x = 20 + 570 * k
            board.paste(tile.crop((0, 30, 550, 400)), (x, row))
            span = m[["v3", "v4"][k]]["p95_p05"]
            text(board, x, row + 377, f"{b}      天空亮度跨度   {span:.3f}  MJy/sr", 18)
        if i == 0:
            loc = mono(
                np.where(
                    valid,
                    0.12 + 0.205 * np.arcsinh(smooth(flat, valid, 2) / 0.22),
                    np.nan,
                )
            ).resize((1492, 1045), Image.Resampling.LANCZOS)
            draw = ImageDraw.Draw(loc)
            for u, v, *_ in np.loadtxt(qa / f"{b}_sky.csv", delimiter=",", skiprows=1):
                draw.ellipse(
                    (u / 2 - 6, v / 2 - 6, u / 2 + 6, v / 2 + 6),
                    outline="#70d8fa",
                    width=2,
                )
            for name, (u, v, r) in rec["spots_xy_radius"].items():
                x, y = u / 2, v / 2
                color = "#ffbc67" if name in ("A", "B") else "#86ffbc"
                draw.ellipse((x - 13, y - 13, x + 13, y + 13), outline=color, width=3)
                draw.rectangle(
                    (x + 15, y - 12, x + 23 + 11 * len(name), y + 14), fill="#101721"
                )
                text(loc, x + 19, y - 8, name, 17, color)
            text(loc, 18, 26, "F770W", 25)
            text(loc, 18, 74, "天空方格", 20, "#70d8fa")
            text(loc, 18, 110, "原凹洞", 20, "#ffbc67")
            text(loc, 18, 146, "旋臂取樣", 20, "#86ffbc")
            loc.save(qa / "locations.png")
    text(
        board,
        20,
        1355,
        "同列同拉伸。顯示時平滑 6 px，亮部飽和。數值取未平滑的 168 格天空中位數，跨度為第 95 與第 5 百分位之差。",
        17,
    )
    board.save(qa / "background.png")


if __name__ == "__main__":
    cv2.setNumThreads(2)
    boards(*map(Path, sys.argv[1:]))
