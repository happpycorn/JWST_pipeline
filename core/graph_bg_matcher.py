import os
import warnings
import numpy as np
from tqdm import tqdm
from astropy.io import fits
from astropy.stats import sigma_clip
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import lsqr
from reproject import reproject_interp
from jwst import datamodels

def _get_footprint(wcs_obj, shape):
    """計算 WCS 的邊界天空座標（相容 GWCS 與傳統 WCS）"""
    ny, nx = shape
    if hasattr(wcs_obj, 'calc_footprint'):
        return wcs_obj.calc_footprint(axes=shape)
    
    corners_x = [0, nx - 1, nx - 1, 0]
    corners_y = [0, 0, ny - 1, ny - 1]
    ra, dec = wcs_obj(corners_x, corners_y)
    return np.column_stack((ra, dec))

def _calc_overlap_diff(slice_A, slice_B):
    """計算切片 B 相對於 A 的純背景亮度差異 (B - A)"""
    coord_A = _get_footprint(slice_A['wcs'], slice_A['data'].shape)
    coord_B = _get_footprint(slice_B['wcs'], slice_B['data'].shape)
    
    min_ra_A, max_ra_A = np.min(coord_A[:, 0]), np.max(coord_A[:, 0])
    min_dec_A, max_dec_A = np.min(coord_A[:, 1]), np.max(coord_A[:, 1])
    
    min_ra_B, max_ra_B = np.min(coord_B[:, 0]), np.max(coord_B[:, 0])
    min_dec_B, max_dec_B = np.min(coord_B[:, 1]), np.max(coord_B[:, 1])
    
    overlap_ra = (min_ra_A <= max_ra_B) and (max_ra_A >= min_ra_B)
    overlap_dec = (min_dec_A <= max_dec_B) and (max_dec_A >= min_dec_B)
    
    if not (overlap_ra and overlap_dec):
        return None 
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        array_B_projected, _ = reproject_interp(
            (slice_B['data'], slice_B['wcs']), 
            slice_A['wcs'], 
            shape_out=slice_A['data'].shape
        )
    
    overlap_mask = ~np.isnan(slice_A['data']) & ~np.isnan(array_B_projected)
    if np.sum(overlap_mask) < 100: 
        return None 
    
    # 提取重疊區的兩者差值
    diff_arr = array_B_projected[overlap_mask] - slice_A['data'][overlap_mask]
    
    # 使用 Sigma-Clipping 濾除重疊區內的恆星或極端值，只留純背景
    clipped_diff = sigma_clip(diff_arr, sigma=3.0, maxiters=3, masked=False)
    
    return float(np.nanmedian(clipped_diff)) # type: ignore

def _solve_global_offsets(n_slices, match_records):
    """建立稀疏矩陣並用 LSQ 解出每個切片的絕對背景 Offset"""
    n_matches = len(match_records)
    
    # 方程式: O_B - O_A = diff
    A = lil_matrix((n_matches + 1, n_slices))
    b = np.zeros(n_matches + 1)
    
    for row, (idx_A, idx_B, diff) in enumerate(match_records):
        A[row, idx_B] = 1
        A[row, idx_A] = -1
        b[row] = diff
        
    # 錨點約束：將第一張圖的 offset 設為 0，避免無限多組解
    A[n_matches, 0] = 1
    b[n_matches] = 0
    
    result = lsqr(A.tocsr(), b) # type: ignore
    return result[0]

def equalize_backgrounds(tweakreg_files: list) -> list:
    """
    💎 核心對外接口：讀取所有 _tweakreg.fits，圖論對齊背景，回傳調整後的 (data, wcs) 列表
    """
    print("    🧠 讀取已對齊的碎片並初始化圖論節點...")
    slices = []
    
    for f in tweakreg_files:
        with datamodels.open(f) as model:
            data = model.data.copy()
            dq = model.dq.copy()       # 🌟 新增：拿取 DQ 矩陣
            gwcs = model.meta.wcs
            
            # 🌟 攔截點：剔除宇宙射線與無效像素
            # DQ != 0 代表該像素有問題 (宇宙射線、壞點等)
            bad_pixels_mask = (dq != 0)
            data[bad_pixels_mask] = np.nan
            
            # 印出來看看我們揪出了多少宇宙射線 (確認這招有沒有效)
            # print(f"      - {os.path.basename(f)}: 擋下了 {np.sum(bad_pixels_mask)} 個壞點")
            
            slices.append({
                'file': os.path.basename(f),
                'data': data,
                'wcs': gwcs
            })
            
    n_slices = len(slices)
    if n_slices <= 1:
        print("    ⚠️ 切片數量小於或等於 1，跳過背景匹配。")
        return [(s['data'], s['wcs']) for s in slices]

    print(f"    🔍 尋找 {n_slices} 個切片之間的交集並計算背景落差...")
    match_records = []
    total_iterations = n_slices * (n_slices - 1) // 2
    
    with tqdm(total=total_iterations, desc="    [背景交集計算]", leave=False) as pbar:
        for i in range(n_slices):
            for j in range(i + 1, n_slices):
                diff = _calc_overlap_diff(slices[i], slices[j])
                if diff is not None:
                    match_records.append((i, j, diff))
                pbar.update(1)
                
    print(f"    ⚖️ 成功建立 {len(match_records)} 個有效邊界約束，求解全局最小平方法...")
    offsets = _solve_global_offsets(n_slices, match_records)
    
    print("    ✨ 套用背景 Offset 修正...")
    equalized_data = []
    for idx, slc in enumerate(slices):
        adjusted_data = slc['data'] - offsets[idx]
        equalized_data.append((adjusted_data, slc['wcs']))
        
    print("    ✅ 全域背景拉平完畢！")
    return equalized_data