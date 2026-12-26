"""共用的回歸測試輸入準備、執行及 FITS 像素比對。"""

import json
import os
from pathlib import Path
from pprint import pformat
import subprocess

import numpy as np

from telescopes.backyard.fitsio import read_image
from telescopes.backyard.manifest import write_text
from telescopes.backyard.run import size_text

PIPELINE = Path(__file__).resolve().parents[1]
REPO_ROOT = PIPELINE.parents[1]
SIRIL = Path(os.environ.get('ASTRO_ROOT') or os.environ.get('PIPE_ROOT') or '/Users/corn/Documents/Siril')


def clone(source, dest):
    if not source.is_file() or source.is_symlink() or dest.resolve() != dest:
        raise ValueError(f'請核對原檔及回歸目錄：{source} → {dest}。')
    if dest.is_file():
        if (dest.stat().st_size, dest.stat().st_mtime_ns) == (source.stat().st_size, source.stat().st_mtime_ns):
            return
        raise ValueError(f'既有回歸輸入與原檔大小或修改時間不同：{dest}。')
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['/bin/cp', '-cp', str(source), str(dest)], check=True)


def stage_set(source, night, directory, count, extension, **declared):
    paths = sorted(path for path in source.iterdir() if path.suffix.lower() == extension)
    if len(paths) != count:
        raise ValueError(f'{source} 有 {len(paths)} 張，預期 {count} 張。')
    for path in paths:
        clone(path, night / directory / path.name)
    return dict(dir=directory, count=count, night=night.name.split('_', 1)[0], binning=1, **declared)


def manifest(night, **data):
    return write_text(night / 'night.py', '\n\n'.join(
        f'{key} = {pformat(value, sort_dicts=False, width=100)}' for key, value in data.items()) + '\n')


def pipe(root, *args):
    env = dict(os.environ, PIPE_ROOT=str(root))
    return subprocess.run([str(PIPELINE / 'pipe'), *args], cwd=PIPELINE, env=env, check=False).returncode


def state_at(root, target, night, stack):
    return json.loads((root / 'Work' / target / night / stack / 'state.json').read_text())


def timings(state):
    rows = [f'| {name} | {stage["seconds"]:.2f} |'
            for name, stage in state.items() if isinstance(stage, dict) and 'seconds' in stage]
    return ['## 各階段耗時', '', '| 階段 | 秒 |', '| --- | ---: |', *rows]


def shape_text(image):
    return ' × '.join(map(str, reversed(image.shape))) + ' px'


def compare(label, new_path, old_path, *, offset=(0, 0)):
    """以舊圖為分母比較。offset 為新圖原點在舊圖的 FITS 像素格位置 (x, y)。"""
    if not new_path.is_file() or not old_path.is_file():
        return f'| {label} | 缺檔 | — | — | — | — | — |', False
    new, _ = read_image(new_path)
    old, _ = read_image(old_path)
    new_size, old_size = shape_text(new), shape_text(old)
    x, y = offset
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(old.shape[-1], x + new.shape[-1]), min(old.shape[-2], y + new.shape[-2])
    if new.shape[:-2] != old.shape[:-2] or x1 <= x0 or y1 <= y0:
        return f'| {label} | 不同，無共同像素格 | {new_size}／{old_size} | — | — | — | — |', False
    different_grid = new.shape != old.shape or offset != (0, 0)
    if different_grid:
        label += f'（重疊 {x1 - x0} × {y1 - y0} px，新原點在舊圖 x={x:+d}、y={y:+d} px）'
    new = new[..., y0-y:y1-y, x0-x:x1-x]
    old = old[..., y0:y1, x0:x1]
    if not np.isfinite(new).all() or not np.isfinite(old).all():
        raise ValueError(f'{label} 有非有限像素，請核對 FITS。')
    diff = np.abs(new - old)
    maximum = float(diff.max())
    same = maximum == 0 and not different_grid
    positive = old != 0
    relative = np.median(diff[positive] / np.abs(old[positive])) if positive.any() else None
    rel_text = f'{relative:.8g}' if relative is not None else '—'
    return (f'| {label} | {"相同" if same else "不同"} | {new_size}／{old_size} | {maximum:.8g} | '
            f'{np.count_nonzero(diff) / diff.size:.8%} | {rel_text} | '
            f'{np.count_nonzero(diff > 1e-5) / diff.size:.8%} |'), same


PIXEL_COLUMNS = [
    '| 項目 | 結果 | 尺寸（新／舊） | 最大絕對差 | 差異像素比例 | 中位數相對差 | 差 > 1e-5 比例 |',
    '| --- | --- | --- | ---: | ---: | ---: | ---: |',
]
