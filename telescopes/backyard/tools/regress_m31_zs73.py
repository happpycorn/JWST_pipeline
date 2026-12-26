#!/usr/bin/env python3
"""M31s ZS73_6D（6D CR2 + Bayer drizzle）回歸：走真正的「資料在下載」流程，再和舊成品比對。

舊成品 M31s/Stacks/nights/ZS73_6D_linear.fits 是 2026-09-30 用 Siril 1.4.1 疊的（FITS PROGRAM = Siril 1.4.1）；
現在是 Siril 1.4.5，所以不預期逐像素相同。這個回歸要確認的是：
1. 下載 → ingest → answer → move → run 整條路徑用真的 6D CR2 和真的 Siril 跑得通（相機時鐘被重設成 2012 年）；
2. qc 的保留／剔除逐幀和舊 frames.csv 一致（舊的剔除 5 張）；
3. 主檔與成品的差異大小，寫進 REGRESSION.md。

跑法（R 是假的根目錄，裡面的 Downloads 是用 APFS `cp -c` 從 M31s/Raw/ZS73+6D/260909 複製的，不多佔空間）：
  PIPE_ROOT=$R ./pipe ingest $R/Downloads/260909
  PIPE_ROOT=$R ./pipe answer <盤點資料夾> Q001=260909 Q002=none Q003=中央大學
  PIPE_ROOT=$R ./pipe move <盤點資料夾>
  在 $R/M31/Raw/260909_ZS73+6D/night.py 把 recipe 改成 dict(framing=None, cosmetic=None)
  PIPE_ROOT=$R ./pipe run 260909_ZS73+6D
  ./tools/regress_m31_zs73.py
舊設定（M31s/Work/siril/ZS73_6D/*.ssf 與 Work/logs/_tests_ZS73_6D_w_noise_*.log）：
calibrate 不帶 -cc、-cfa -equalize_cfa；register -2pass；qc k=3；drizzle scale 1 pixfrac 1 square，-flat=主平場；
stack rej w 3 3 -norm=addscale -weight=noise -output_norm，framing 用 Siril 預設。除 framing 與 cosmetic 外都是現在的預設配方。
"""

import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from regression import PIXEL_COLUMNS, SIRIL, compare, state_at, timings, write_text
from telescopes.backyard.fitsio import read_image

ROOT = SIRIL / 'Work' / '_regress' / 'm31_zs73'
OLD = SIRIL / 'M31'
NIGHT, STACK = '260909_ZS73+6D', 'stack_M31'


def drops_from_csv(path, file_col, decision_col, keep_word):
    with path.open(encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    return {Path(row[file_col]).name for row in rows if row[decision_col] != keep_word}, len(rows)


def product_breakdown(new_path, old_path):
    """成品差異依亮度分層：背景、亮星核心各差多少，大差異有幾個像素。單位都是 Siril 正規化值（×65535 = ADU）。"""
    new, _ = read_image(new_path)
    old, _ = read_image(old_path)
    diff, level = np.abs(new - old).max(0), old.max(0)
    background = float(np.median(old, axis=(1, 2)).max())
    lines = ['## 成品差異分層', '',
             f'背景中位數（三通道取最大）{background:.6f}（{background * 65535:.0f} ADU）。差異取三通道最大值。', '',
             '| 舊圖亮度 | 像素數 | 相對差中位數 | 相對差 > 1e-5 的比例 |', '| --- | ---: | ---: | ---: |']
    for low, high in [(0, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 2)]:
        chosen = (level >= low) & (level < high)
        if chosen.any():
            relative = diff[chosen] / np.maximum(level[chosen], 1e-9)
            lines.append(f'| {low:g}–{high:g} | {int(chosen.sum())} | {np.median(relative):.2e} | '
                         f'{np.mean(diff[chosen] > 1e-5):.2%} |')
    counts = '、'.join(f'> {limit:g}（{limit * 65535:.0f} ADU）：{int(np.count_nonzero(diff > limit))} px'
                       for limit in (1e-3, 1e-2, 5e-2))
    ratio = '、'.join(f'{value:.7f}' for value in new.mean(axis=(1, 2)) / old.mean(axis=(1, 2)))
    lines += ['', f'絕對差 {counts}，全圖 {diff.size} px。各通道全圖平均值 新／舊 = {ratio}。', '']
    return lines


def main():
    target = ROOT / 'M31' / 'Stacks'
    new_masters, old_masters = ROOT / 'M31' / 'Masters' / NIGHT, OLD / 'Masters'
    pairs = [('平場暗場', 'master_flatdark_2s_ISO100', '6D_flatdark_ISO100_2s'),
             ('暗場', 'master_dark_10s_ISO1600', '6D_dark_ISO1600_10s'),
             ('平場', 'master_flat_2s_ISO100', 'ZS73_flat')]
    rows = [compare(label, new_masters / f'{new}.fits', old_masters / f'{old}.fits') for label, new, old in pairs]
    rows.append(compare('成品', target / f'{NIGHT}_linear.fits', OLD / 'Stacks' / 'nights' / 'ZS73_6D_linear.fits'))
    new_drops, new_total = drops_from_csv(target / f'{NIGHT}_linear_frames.csv', '原檔名', '決定', '保留')
    old_drops, old_total = drops_from_csv(OLD / 'Stacks' / 'nights' / 'ZS73_6D_frames.csv', 'file', 'decision', 'keep')
    same_qc = new_drops == old_drops and new_total == old_total
    lines = ['# M31s ZS73_6D 回歸（6D CR2 + Bayer drizzle）', '',
             __doc__.strip(), '',
             '## qc 剔除', '',
             f'- 舊：{old_total} 張中剔除 {len(old_drops)} 張：{", ".join(sorted(old_drops))}',
             f'- 新：{new_total} 張中剔除 {len(new_drops)} 張：{", ".join(sorted(new_drops))}',
             f'- 結果：{"一致" if same_qc else "不一致"}', '',
             '## 像素比對', '', *PIXEL_COLUMNS, *(row for row, _ in rows), '',
             '像素值使用 Siril 正規化浮點值（ADU／65535）。相對差以舊圖非零像素的絕對值為分母。'
             '舊檔是 Siril 1.4.1、新檔是 Siril 1.4.5，不同版本不預期逐像素相同。', '',
             *product_breakdown(target / f'{NIGHT}_linear.fits', OLD / 'Stacks' / 'nights' / 'ZS73_6D_linear.fits'),
             *timings(state_at(ROOT, 'M31', NIGHT, STACK)), '']
    write_text(ROOT / 'REGRESSION.md', '\n'.join(lines))
    print('\n'.join(lines))
    return 0 if same_qc else 1


if __name__ == '__main__':
    raise SystemExit(main())
