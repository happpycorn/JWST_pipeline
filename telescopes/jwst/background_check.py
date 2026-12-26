"""比較背景配對的兩種統計量：sigma-clip 後的中位數，與管線採用的 mode。

兩者用同一組重疊像素，每次只讀一對切片。這裡量的是配對網的自洽程度，殘差比較低
不代表天空背景就是平的。
"""

import json
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clip
from jwst import datamodels
from reproject import reproject_interp

import config
from telescopes.jwst.graph_bg_matcher import (
    _get_footprint,
    _robust_mode,
    _select_matching_edges,
    _solve_global_offsets,
)


def _load(path):
    with datamodels.open(path) as model:
        data = model.data.copy()
        data[model.dq != 0] = np.nan
        return data, model.meta.wcs


def _footprint(path):
    with fits.open(path, memmap=True) as hdul:
        shape = hdul["SCI"].data.shape
    with datamodels.open(path) as model:
        corners = _get_footprint(model.meta.wcs, shape)
    return tuple(f(corners[:, axis]) for axis in (0, 1) for f in (np.min, np.max))


def _central(footprints, limit):
    """離整批中心最近的 limit 張，讓子集自己也是一片相連的重疊網。"""
    centers = np.array([((a + b) / 2, (c + d) / 2) for a, b, c, d in footprints])
    return np.argsort(np.linalg.norm(centers - centers.mean(axis=0), axis=1))[:limit]


def _residual_rms(records, offsets):
    left = [diff - (offsets[j] - offsets[i]) for i, j, diff in records]
    return float(np.sqrt(np.mean(np.square(left))))


def compare(stage3, output, limit=48, k=10):
    """讀 stage3 裡的 *_tweakreg.fits，把比較結果寫成新的 JSON 檔。limit=0 代表全部。"""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"檔案已存在：{output}")
    if limit < 0 or limit == 1 or k < 1:
        raise ValueError("limit 要是 0 或至少 2，k 至少 1")
    files = sorted(str(p) for p in Path(stage3).glob("*_tweakreg.fits"))
    if len(files) < 2:
        raise FileNotFoundError(f"{stage3} 裡至少要有兩張 *_tweakreg.fits")
    print(f"{stage3} 共 {len(files)} 張切片")
    footprints = [_footprint(f) for f in files]
    if limit and limit < len(files):
        keep = _central(footprints, limit)
        files, footprints = [files[i] for i in keep], [footprints[i] for i in keep]
    n = len(files)
    pairs, n_overlap, n_bridge = _select_matching_edges(n, footprints, k)
    print(f"比較 {n} 張，{len(pairs)} 組配對 (重疊 {n_overlap} 組，橋接 {n_bridge} 組)")

    records = {"median": [], "mode": []}
    for done, (i, j) in enumerate(sorted(pairs), 1):
        (a, wcs_a), (b, wcs_b) = _load(files[i]), _load(files[j])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            b, _ = reproject_interp((b, wcs_b), wcs_a, shape_out=a.shape)
        both = np.isfinite(a) & np.isfinite(b)
        if both.sum() >= 100:
            diff = b[both] - a[both]
            clipped = sigma_clip(diff, sigma=3.0, maxiters=3, masked=False)
            records["median"].append((i, j, float(np.nanmedian(clipped))))
            records["mode"].append((i, j, _robust_mode(diff)))
        if done % 20 == 0:
            print(f"  {done}/{len(pairs)} 組完成", flush=True)
    if not records["median"]:
        raise ValueError("沒有任何一組重疊達到 100 個共同像素")

    offsets = {name: _solve_global_offsets(n, r) for name, r in records.items()}
    rms = {name: _residual_rms(r, offsets[name]) for name, r in records.items()}
    delta = np.array([m[2] - d[2] for m, d in zip(records["mode"], records["median"])])
    # 兩組解都只差一個共同常數，扣掉第一張才不會看到假的整體平移。
    moved = offsets["mode"] - offsets["median"]
    moved = moved - moved[0]
    report = {
        "slices": [Path(f).name for f in files],
        "k": k,
        "mode_config": {a: v for a, v in vars(config).items() if a.startswith("BG_MATCH_STAT_")},
        "offsets_median": offsets["median"].tolist(),
        "offsets_mode": offsets["mode"].tolist(),
        "n_slices": n,
        "n_pairs": len(delta),
        "diff_delta_mean": float(delta.mean()),
        "diff_delta_std": float(delta.std()),
        "diff_delta_frac_over_1e-3": float(np.mean(np.abs(delta) > 0.001)),
        "rms_median": rms["median"],
        "rms_mode": rms["mode"],
        "offset_delta_std": float(moved.std()),
        "offset_delta_max": float(np.max(np.abs(moved))),
    }
    print(f"mode − median：平均 {delta.mean():+.6f}，標準差 {delta.std():.6f}")
    print(f"自洽殘差 RMS：median {rms['median']:.6f}，mode {rms['mode']:.6f}")
    print(f"最終 offset 的差：標準差 {moved.std():.6f}，最大 {np.max(np.abs(moved)):.6f}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "x") as handle:
        json.dump(report, handle, indent=2)
    print(f"結果已存到 {output}")
    return report
