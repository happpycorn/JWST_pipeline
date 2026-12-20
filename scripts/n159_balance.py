"""Compare the selected N159 wavelet balance Q with P and O."""

import argparse
import tempfile
from pathlib import Path

import cv2 as cv
import n159_wavelets as wave
import numpy as np
import tifffile
from PIL import Image, ImageDraw, ImageFont

SELECTED = {"Q": (1.08, 1.13, 1.55)}
LABELS = {"P": "雲層優先", "Q": "細絲與雲層", "O": "細絲優先"}
PRESETS = {**wave.PRESETS, **SELECTED}


def pair(t, out, previous):
    """Check the screen composite and compare fine and broad contrast before stars."""
    data = wave.arrays(t)
    frames = [
        tifffile.memmap(folder / f"N159_{k}.tif", mode="r")
        for folder, k in [(previous, "P"), (out, "Q")]
    ]
    w, h = 744, 360
    panel = Image.new("RGB", (2 * w + 36, 2 * h + 84), "#0b1018")
    draw = ImageDraw.Draw(panel)
    font = ImageFont.truetype("/mnt/c/Windows/Fonts/msjhbd.ttc", 23)
    for col, label in enumerate(["P    雲層優先", "Q    細絲與雲層"]):
        draw.text(
            (16 + col * (w + 12), 30), label, font=font, anchor="lm", fill="#edf3ff"
        )
    for i, (name, x, y) in enumerate(wave.nd.AREAS):
        sky, light, guard, layers = wave.region(data, x - 920, y - 530, 1840, 1060)
        contrast = []
        for j, k in enumerate(["P", "Q"]):
            gain = wave.gain(light, guard, layers, PRESETS[k])
            z = wave.nd.scale(sky, gain, 1.0)
            lum = z @ wave.nd.tint.j.Y
            fine = lum - wave.nd.blur(lum, 4)
            coarse = wave.nd.blur(
                cv.resize(lum, (460, 265), interpolation=cv.INTER_AREA), 9
            )
            contrast.append([np.std(fine), np.std(coarse - wave.nd.blur(coarse, 30))])
            final = frames[j][y - 530 : y + 530, x - 920 : x + 920].astype("f") / 65535
            if j == 0:
                stars = (final - z) / np.maximum(1 - z, 1e-6)
            else:
                diff = np.max(np.abs(final - (z + (1 - z) * stars))) * 65535
                assert diff < 2, diff
            if i in (0, 2):
                crop = z[230:830, 300:1540]
                im = Image.fromarray(np.uint8(crop * 255 + 0.5)).resize(
                    (w, h), Image.Resampling.LANCZOS
                )
                panel.paste(im, (12 + j * (w + 12), 60 + (i // 2) * (h + 12)))
        print(
            name,
            "Q/P fine & broad change (%)",
            np.round(100 * (np.array(contrast[1]) / contrast[0] - 1), 2),
            "star check",
            round(float(diff), 2),
            flush=True,
        )
    panel.save(
        out / "P_Q.jpg", quality=99, subsampling=0, icc_profile=wave.nd.base.icc()
    )


def publish(root, t, out):
    previous = root / "25_N159_wavelets"
    wave.render(root, t, out, presets=SELECTED)
    pair(t, out, previous)
    data = wave.crops(
        root,
        t,
        out,
        labels=LABELS,
        presets=PRESETS,
        references={"P": previous, "O": previous},
    )
    wave.viewer(out, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(6)
    out = args.out or args.root / "26_N159_balance"
    with tempfile.TemporaryDirectory(prefix="n159_mix_", dir=Path.home()) as work:
        t = Path(work)
        wave.nd.prepare(args.root, t)
        wave.prepare_groups(args.root, t)
        publish(args.root, t, out)
