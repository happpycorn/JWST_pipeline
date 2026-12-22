#!/usr/bin/env python3
"""Compare clipped median and the pipeline mode on identical overlap pixels.

Read one pair of detector slices at a time. This measures relative graph
consistency. A lower residual alone does not prove the sky is flat.
"""
import sys
import json
import argparse
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clip
from reproject import reproject_interp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # Establish CRDS paths before importing JWST.
from jwst import datamodels
from core.graph_bg_matcher import (
    _get_footprint, _robust_mode, _select_matching_edges, _solve_global_offsets,
)

def _load_slice(f):
    with datamodels.open(f) as model:
        data = model.data.copy()
        dq = model.dq.copy()
        gwcs = model.meta.wcs
    data[dq != 0] = np.nan
    return data, gwcs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage3", type=Path, help="Directory with *_tweakreg.fits slices")
    ap.add_argument("--output", type=Path, required=True, help="New JSON report")
    ap.add_argument("--limit", type=int, default=48,
                     help="只取空間上連續的這麼多張切片做比較 (0=全部)")
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()

    if args.output.exists():
        ap.error(f"Refusing to replace {args.output}")
    if args.limit < 0 or args.limit == 1 or args.k < 1:
        ap.error("Use --limit 0 or at least 2, and --k at least 1")
    all_files = sorted(str(p) for p in args.stage3.glob("*_tweakreg.fits"))
    if len(all_files) < 2:
        ap.error("Need at least two *_tweakreg.fits slices")
    print(f"{len(all_files)} slices in {args.stage3}")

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

    if not median_records:
        ap.error("No usable overlaps with at least 100 common pixels")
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
        "slices": [Path(f).name for f in files],
        "k": args.k,
        "mode_config": {k: v for k, v in vars(config).items() if k.startswith("BG_MATCH_STAT_")},
        "offsets_median": offsets_med.tolist(),
        "offsets_mode": offsets_mode.tolist(),
        "n_slices": n, "n_pairs": len(median_records),
        "diff_delta_mean": float(delta.mean()), "diff_delta_std": float(delta.std()),
        "diff_delta_frac_over_1e-3": float(np.mean(np.abs(delta) > 0.001)),
        "rms_median": rms_med, "rms_mode": rms_mode,
        "offset_delta_std": float(off_delta.std()),
        "offset_delta_max": float(np.max(np.abs(off_delta))),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "x") as fh:
        json.dump(out, fh, indent=2)
    print(f"\n結果已存到 {args.output}")


if __name__ == "__main__":
    main()
