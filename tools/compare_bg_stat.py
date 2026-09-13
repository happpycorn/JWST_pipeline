#!/usr/bin/env python3
"""
比較背景配對用的統計量：現行 median (sigma=3, maxiters=3) vs 模擬官方
skymatch 的 mode (nclip=5, lsig=usig=4.0, binwidth=0.1，仿 stsci.imagestats
的直方圖峰值估計)。

同一批真實重疊像素只做一次 reproject_interp，兩種統計量都從同一份重疊
陣列算出來，避免重複投影浪費時間，也保證是公平比較（差異只來自統計量
本身，不是重新取樣引入的雜訊）。

刻意單執行緒、逐對載入資料，不像正式 pipeline 一次把整批全部載進記憶體
── 現在 Terzan 5 主管線還在同一台 11GB RAM 的機器上跑，這個分析不該跟
正式流程搶記憶體害它被 OOM killer 打斷。跑起來會比正式管線的平行版慢，
但這只是一次性驗證用，不追求速度。
"""
import sys
import glob
import json
import argparse
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clip
from reproject import reproject_interp
from jwst import datamodels

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.graph_bg_matcher import _get_footprint, _select_matching_edges, _solve_global_offsets

BAND_DIR = Path("/mnt/d/Processed_JWST_Data/Terzan 5/F277W/04_stage3")
K_NEIGHBORS = 10
SUBSET_LIMIT = 48  # 只取空間上連續的一小塊，避免跟主管線搶記憶體/CPU 搶好幾小時
OUT_JSON = Path("/tmp/claude-0/-home-corn-JWST/17cb4e62-1d04-4f01-92d0-acc11130d7c5/scratchpad/bg_stat_compare.json")


def _robust_mode(arr, nclip=5, lsig=4.0, usig=4.0, binwidth=0.1):
    """
    仿 stsci.imagestats 的 mode 估計（jwst 官方 skymatch 預設用的統計量）：
    先做 nclip 輪 sigma-clipping 收斂出 mean/std，binwidth 用「收斂後的
    std」換算成實際 bin 寬度，min/max 則用原始未裁切陣列的全範圍去建直
    方圖（跟官方 C 實作一致：clip 只用來決定 bin 寬度，直方圖統計仍吃全部
    像素），取峰值 bin 後用左右鄰居的高度差做拋物線內插，得到次 bin 解析
    度的眾數估計。
    """
    arr = arr[np.isfinite(arr)]
    if arr.size < 20:
        return float("nan")
    mean, std = float(np.mean(arr)), float(np.std(arr))
    lo, hi = float(arr.min()), float(arr.max())
    for _ in range(nclip):
        clipmin, clipmax = mean - lsig * std, mean + usig * std
        sel = (arr >= clipmin) & (arr <= clipmax)
        if sel.sum() < 20:
            break
        mean, std = float(arr[sel].mean()), float(arr[sel].std())
        if std <= 0:
            break

    hwidth = binwidth * std
    drange = hi - lo
    if hwidth <= 0 or drange <= 0 or hwidth > drange:
        return mean
    nbins = int(drange / hwidth) + 1
    dz = drange / (nbins - 1) if nbins > 1 else drange
    hist, _ = np.histogram(arr, bins=nbins, range=(lo, lo + dz * nbins))
    peak = int(np.argmax(hist))
    if peak == 0 or peak == nbins - 1:
        return lo + (peak + 0.5) * hwidth
    dh1, dh2 = float(hist[peak] - hist[peak - 1]), float(hist[peak] - hist[peak + 1])
    denom = dh1 + dh2
    frac = 0.5 * (dh1 - dh2) / denom if denom != 0 else 0.5
    return lo + (peak + frac) * hwidth


def _load_slice(f):
    with datamodels.open(f) as model:
        data = model.data.copy()
        dq = model.dq.copy()
        gwcs = model.meta.wcs
    data[dq != 0] = np.nan
    return data, gwcs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=SUBSET_LIMIT,
                     help="只取空間上連續的這麼多張切片做比較 (0=全部)")
    ap.add_argument("--k", type=int, default=K_NEIGHBORS)
    args = ap.parse_args()

    all_files = sorted(glob.glob(str(BAND_DIR / "*_tweakreg.fits")))
    print(f"band 共 {len(all_files)} 個切片 (來源: {BAND_DIR})")

    all_footprints, all_shapes = [], []
    for f in all_files:
        with fits.open(f, memmap=True) as hdul:
            all_shapes.append(hdul["SCI"].data.shape)
        with datamodels.open(f) as model:
            gwcs = model.meta.wcs
        coord = _get_footprint(gwcs, all_shapes[-1])
        all_footprints.append((
            np.min(coord[:, 0]), np.max(coord[:, 0]),
            np.min(coord[:, 1]), np.max(coord[:, 1]),
        ))

    if args.limit and args.limit < len(all_files):
        # 取空間上連續的一小塊：以全部切片 bounding box 中心點為基準，
        # 按距離排序，取最近的 N 個，保證這個子集本身是一片連續的重疊網
        centers = np.array([
            ((fp[0] + fp[1]) / 2, (fp[2] + fp[3]) / 2) for fp in all_footprints
        ])
        centroid = centers.mean(axis=0)
        dist = np.linalg.norm(centers - centroid, axis=1)
        idx = np.argsort(dist)[:args.limit]
        files = [all_files[i] for i in idx]
        footprints = [all_footprints[i] for i in idx]
        print(f"取空間上最靠近整批中心的 {len(files)} 個切片做子集比較 (k_neighbors={args.k})")
    else:
        files = all_files
        footprints = all_footprints
        print(f"使用全部 {len(files)} 個切片 (k_neighbors={args.k})")

    n = len(files)
    candidate_pairs, n_full, n_bridge = _select_matching_edges(n, footprints, args.k)
    print(f"候選配對: {len(candidate_pairs)} 組 (全部 bbox 重疊 {n_full} 組, 橋接 {n_bridge} 組)")

    median_records, mode_records = [], []
    n_done = 0
    for i, j in sorted(candidate_pairs):
        data_A, wcs_A = _load_slice(files[i])
        data_B, wcs_B = _load_slice(files[j])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            proj_B, _ = reproject_interp((data_B, wcs_B), wcs_A, shape_out=data_A.shape)
        mask = np.isfinite(data_A) & np.isfinite(proj_B)
        n_done += 1
        if mask.sum() < 100:
            continue
        diff = proj_B[mask] - data_A[mask]

        med_diff = float(np.nanmedian(sigma_clip(diff, sigma=3.0, maxiters=3, masked=False)))
        mode_diff = _robust_mode(diff)

        median_records.append((i, j, med_diff))
        mode_records.append((i, j, mode_diff))
        if n_done % 20 == 0:
            print(f"  {n_done}/{len(candidate_pairs)} 組完成...")

    print(f"有效配對: {len(median_records)} / {len(candidate_pairs)}")

    diffs_med = np.array([r[2] for r in median_records])
    diffs_mode = np.array([r[2] for r in mode_records])
    delta = diffs_mode - diffs_med
    print("\n== 逐配對統計量差異 (mode - median) ==")
    print(f"  平均 {delta.mean():+.6f}  中位數 {np.median(delta):+.6f}  標準差 {delta.std():.6f}")
    print(f"  |差異| > 0.001 的配對: {np.sum(np.abs(delta) > 0.001)} / {len(delta)}")
    worst = int(np.argmax(np.abs(delta)))
    print(f"  最大差異: {delta[worst]:+.6f} (配對 {median_records[worst][:2]}, "
          f"median={diffs_med[worst]:+.6f}, mode={diffs_mode[worst]:+.6f})")

    offsets_med = _solve_global_offsets(n, median_records)
    offsets_mode = _solve_global_offsets(n, mode_records)

    def _residual_rms(records, offsets):
        res = np.array([diff - (offsets[j] - offsets[i]) for i, j, diff in records])
        return float(np.sqrt(np.mean(res ** 2)))

    rms_med = _residual_rms(median_records, offsets_med)
    rms_mode = _residual_rms(mode_records, offsets_mode)
    print("\n== 全域最小平方解出的殘差 (應趨近 0，越小代表整批配對彼此越自洽) ==")
    print(f"  median 法: RMS 殘差 = {rms_med:.6f}")
    print(f"  mode   法: RMS 殘差 = {rms_mode:.6f}")

    off_delta = offsets_mode - offsets_med
    off_delta -= off_delta[0]  # 兩邊都用同一張圖當錨點，扣掉錨點本身避免看到假的整體平移
    print("\n== 兩種統計量各自解出的最終 offset，差異多大 (扣掉共同錨點後) ==")
    print(f"  標準差 {off_delta.std():.6f}  最大 |差異| {np.max(np.abs(off_delta)):.6f}")

    out = {
        "n_slices": n, "n_pairs": len(median_records),
        "diff_delta_mean": float(delta.mean()), "diff_delta_std": float(delta.std()),
        "diff_delta_frac_over_1e-3": float(np.mean(np.abs(delta) > 0.001)),
        "rms_median": rms_med, "rms_mode": rms_mode,
        "offset_delta_std": float(off_delta.std()),
        "offset_delta_max": float(np.max(np.abs(off_delta))),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\n結果已存到 {OUT_JSON}")


if __name__ == "__main__":
    main()
