"""沿用 restack 的主檔亮度、暗角與黑位檢查。"""

import numpy as np

from .checks import pedestal
from .fitsio import read_image

TOO_BRIGHT, DIM = 0.80, 0.10
BIAS_TOL = 0.03


def green_parity(a):
    """用中央兩種 CFA 奇偶位置的中位數判斷綠色像素。"""
    h, w = a.shape
    r0, r1 = max(0, h // 2 - 100), min(h, h // 2 + 100)
    c0, c1 = max(0, w // 2 - 100), min(w, w // 2 + 100)
    medians = [green_window(a, parity, r0, r1, c0, c1) for parity in (0, 1)]
    return 0 if medians[0] > medians[1] else 1


def green_window(a, parity, r0, r1, c0, c1):
    region = a[r0:r1, c0:c1]
    rr = np.arange(r0, r1)[:, None]
    cc = np.arange(c0, c1)[None, :]
    selected = region[((rr + cc) & 1) == parity]
    return float(np.median(selected if selected.size else region))


def flat_numbers(a):
    if a.ndim == 3:
        a = a[1]
    h, w = a.shape
    parity = green_parity(a)
    r0, c0 = int(h * .45), int(w * .45)
    center = green_window(a, parity, r0, max(r0 + 1, int(h * .55)), c0, max(c0 + 1, int(w * .55)))
    ch, cw = max(1, int(h * .04)), max(1, int(w * .04))
    inset_r, inset_c = int(h * .005), int(w * .005)
    corners = [green_window(a, parity, r, r + ch, c, c + cw)
               for r in (inset_r, h - inset_r - ch) for c in (inset_c, w - inset_c - cw)]
    return center, corners


def adu_text(value):
    return f'{round(value)} ADU（Siril 正規化 {value / 65535:.7f}）'


def check_master(path, kind, camera, declared, expected):
    data, header = read_image(path)
    scale = 65535 if header['BITPIX'] < 0 else 1
    if data.shape[-2:] != expected[::-1]:
        return False, f'尺寸 {data.shape[-1]} × {data.shape[-2]} px，預期 {expected[0]} × {expected[1]} px。'
    if not np.isfinite(data).all():
        return False, '主檔有非有限像素，請核對 FITS 像素資料。'
    black, _ = pedestal(camera, declared.get('offset', header.get('OFFSET')))
    if black is None:
        black = 0
    if kind == 'flat':
        center, corners = flat_numbers(data)
        level = center * scale / (camera.get('white', 65535) - black)
        ratio = float(np.mean(corners)) / center if center else float('nan')
        ok = 0 < level <= TOO_BRIGHT and ratio <= .97
        verdict = ('過亮，疑似剪裁' if level > TOO_BRIGHT else '暗角不足或像素無效' if not ok else
                   '偏暗，可使用' if level < DIM else '亮度正常')
        corners_text = '、'.join(adu_text(v * scale) for v in corners)
        return ok, (f'{verdict}，中央 {adu_text(center * scale)}，相對滿刻度 {level:.2%}，'
                    f'四角／中央 {ratio:.4f}（綠色像素）。四角依 FITS 列順序為 {corners_text}。')
    level = float(np.median(data)) * scale
    if kind == 'bias':
        ok = abs(level - black) <= max(BIAS_TOL * black, 8)
        return ok, f'中位數 {adu_text(level)}，預期黑位 {adu_text(black)}。'
    hot = float(np.percentile(data, 99.99)) * scale - black
    return level - black > -15, (f'中位數 {adu_text(level)}，高於黑位 {adu_text(level - black)}，'
                                f'第 99.99 百分位高於黑位 {adu_text(hot)}。')
