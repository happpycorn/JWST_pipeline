import warnings
from astropy import wcs
import numpy as np
from astropy.io import fits
from astropy.stats import mad_std
from astropy.wcs import WCS
import os
from reproject import reproject_interp
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import lsqr
from jwst import datamodels

def _remove_1f_noise_from_array(sci_data, num_amps=1):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        global_med = np.nanmedian(sci_data)
    
    global_mad = mad_std(sci_data, ignore_nan=True)
    threshold = global_med + 0.5 * global_mad
    bg_mask = sci_data < threshold

    width = sci_data.shape[1]
    amp_width = width // num_amps

    for amp in range(num_amps):
        start_col = amp * amp_width
        end_col = width if amp == num_amps - 1 else (amp + 1) * amp_width
        
        for row_idx in range(sci_data.shape[0]):
            segment_data = sci_data[row_idx, start_col:end_col]
            segment_mask = bg_mask[row_idx, start_col:end_col]
            valid_pixels = segment_data[segment_mask]
            
            if len(valid_pixels) > 0:
                bg_median = np.nanmedian(valid_pixels)
                offset = bg_median - global_med
                sci_data[row_idx, start_col:end_col] -= offset
                
    return sci_data

def destripe_1f_noise(fits_path):
    with fits.open(fits_path, mode='update') as hdul:
        if hdul[0].header.get('DESTRIPE', False):                   # type: ignore
            return fits_path
        
        instrument = hdul[0].header.get('INSTRUME', '').strip().upper() # type: ignore
        amps_to_use = 4 if instrument == 'NIRCAM' else 1

        _remove_1f_noise_from_array(hdul['SCI'].data, num_amps=amps_to_use)               # type: ignore

        hdul[0].header['DESTRIPE'] = (True, '1/f noise removed')    # type: ignore
        hdul.flush()
        
    return fits_path

def read_and_mask_image(fits_path):
    """
    通用影像讀取函數 (支援真實 GWCS 讀取)
    """
    # 捨棄 fits.open，改用官方的 datamodels 來開啟檔案
    with datamodels.open(fits_path) as model:
        # 【關鍵！】這行會把包含複雜非線性畸變與 TweakReg 校正的真實 WCS 抽出來
        real_gwcs = model.meta.wcs 
        
        data = model.data.copy()
        instrument = model.meta.instrument.name.strip().upper()
        
        slices = []
        
        if instrument == 'NIRCAM':
            width = data.shape[1] // 4 
            for i in range(4):
                x_start = i * width
                x_end = (i + 1) * width
                
                slices.append({
                    'file': os.path.basename(fits_path),
                    'amp_idx': i,
                    'data': data[:, x_start:x_end],
                    'wcs': wcs[:, x_start:x_end] 
                })
        else:
            # MIRI 整張圖直接回傳
            slices.append({
                'file': os.path.basename(fits_path),
                'amp_idx': 0,
                'data': data,
                'wcs': real_gwcs  # 把真實的 GWCS 傳給後面的 reproject
            })
            
    return slices

# def read_and_mask_image(fits_path):
#     """
#     通用影像讀取與 Mask 函數：
#     1. 讀取並套用 DQ 遮罩（過濾宇宙射線）
#     2. 自動判斷儀器，NIRCam 切 4 塊，MIRI/其他則不切分
#     """
#     hdul = fits.open(fits_path)
#     data = hdul['SCI'].data.copy() # type: ignore
#     header = hdul['SCI'].header # type: ignore
#     wcs = WCS(header)
    
#     # 讀取儀器名稱
#     instrument = hdul[0].header.get('INSTRUME', '').strip().upper() # type: ignore
    
#     # 處理宇宙射線遮罩 (Bit 4 = 16)
#     if 'DQ' in hdul:
#         dq_data = hdul['DQ'].data # type: ignore
#         outlier_mask = (dq_data & 16) != 0
#         data[outlier_mask] = np.nan
        
#         num_flagged = np.sum(outlier_mask)
#         if num_flagged > 0:
#             print(f"  [DQ Mask] {os.path.basename(fits_path)} 已過濾 {num_flagged} 個壞點")
            
#     slices = []
    
#     # 根據儀器決定是否切分
#     if instrument == 'NIRCAM':
#         width = data.shape[1] // 4 
#         for i in range(4):
#             x_start = i * width
#             x_end = (i + 1) * width
            
#             slices.append({
#                 'file': os.path.basename(fits_path),
#                 'amp_idx': i,
#                 'data': data[:, x_start:x_end],
#                 'wcs': wcs[:, x_start:x_end]
#             })
#     else:
#         # MIRI 或是其他儀器，直接把整張圖當作一個 Slice
#         slices.append({
#             'file': os.path.basename(fits_path),
#             'amp_idx': 0,
#             'data': data,
#             'wcs': wcs
#         })
        
#     hdul.close()
#     return slices

def split_nircam_image(fits_path):
    """將 NIRCam 影像垂直切成 4 份，並返回帶有更新 WCS 的物件列表"""
    hdul = fits.open(fits_path)
    data = hdul['SCI'].data # type: ignore
    header = hdul['SCI'].header # type: ignore
    wcs = WCS(header)
    
    slices = []
    # NIRCam 通常是 2048x2048，切成 4 個 2048x512 的區塊
    width = data.shape[1] // 4 
    
    for i in range(4):
        x_start = i * width
        x_end = (i + 1) * width
        
        # 切分數據
        slice_data = data[:, x_start:x_end]
        
        # 切分 WCS (Astropy WCS 切片順序為 [y, x])
        slice_wcs = wcs[:, x_start:x_end]
        
        slices.append({
            'file': os.path.basename(fits_path),
            'amp_idx': i,
            'data': slice_data,
            'wcs': slice_wcs
        })
        
    hdul.close()
    return slices

def _get_footprint(wcs_obj, shape):
    """
    通用 Footprint 計算器：
    相容傳統 Astropy WCS 與 JWST GWCS 的邊界座標計算。
    """
    ny, nx = shape
    
    # 如果是傳統 Astropy WCS，直接用內建方法
    if hasattr(wcs_obj, 'calc_footprint'):
        return wcs_obj.calc_footprint(axes=shape)
    
    # 如果是 JWST 的 GWCS，手動計算四個角落 (X, Y 順序)
    corners_x = [0, nx - 1, nx - 1, 0]
    corners_y = [0, 0, ny - 1, ny - 1]
    
    # GWCS 可以像函數一樣直接呼叫來轉換座標
    ra, dec = wcs_obj(corners_x, corners_y)
    
    # 組合成與 calc_footprint 相同的格式: [[ra1, dec1], [ra2, dec2], ...]
    return np.column_stack((ra, dec))


def calc_overlap_diff(slice_A, slice_B):
    """計算 B 相對於 A 的平均亮度差異 (B - A)"""
    
    # 🌟 修改這兩行，改用我們新寫的通用函數
    coord_A = _get_footprint(slice_A['wcs'], slice_A['data'].shape)
    coord_B = _get_footprint(slice_B['wcs'], slice_B['data'].shape)
    
    # --- 下面的程式碼保持完全不變 ---
    min_ra_A, max_ra_A = np.min(coord_A[:, 0]), np.max(coord_A[:, 0])
    min_dec_A, max_dec_A = np.min(coord_A[:, 1]), np.max(coord_A[:, 1])
    
    min_ra_B, max_ra_B = np.min(coord_B[:, 0]), np.max(coord_B[:, 0])
    min_dec_B, max_dec_B = np.min(coord_B[:, 1]), np.max(coord_B[:, 1])
    
    overlap_ra = (min_ra_A <= max_ra_B) and (max_ra_A >= min_ra_B)
    overlap_dec = (min_dec_A <= max_dec_B) and (max_dec_A >= min_dec_B)
    
    if not (overlap_ra and overlap_dec):
        return None 
    
    array_B_projected, _ = reproject_interp(
        (slice_B['data'], slice_B['wcs']), 
        slice_A['wcs'], 
        shape_out=slice_A['data'].shape
    )
    
    overlap_mask = ~np.isnan(slice_A['data']) & ~np.isnan(array_B_projected)
    
    if np.sum(overlap_mask) < 100: 
        return None 
        
    diff = np.nanmedian(array_B_projected[overlap_mask] - slice_A['data'][overlap_mask])
    return diff

def solve_global_offsets(slices, match_records):
    """
    match_records 是一個 list of tuples: (idx_A, idx_B, diff_B_minus_A)
    回傳每個 slice 應該扣除的 offset 陣列
    """
    n_slices = len(slices)
    n_matches = len(match_records)
    
    # 建立稀疏矩陣 A 和向量 b
    # 方程式: O_B - O_A = diff
    A = lil_matrix((n_matches + 1, n_slices))
    b = np.zeros(n_matches + 1)
    
    for row, (idx_A, idx_B, diff) in enumerate(match_records):
        A[row, idx_B] = 1
        A[row, idx_A] = -1
        b[row] = diff
        
    # 增加一個約束條件：將第一張圖（或整體平均）的 offset 設為 0，避免無限多組解
    A[n_matches, 0] = 1
    b[n_matches] = 0
    
    # 使用最小平方法求解
    result = lsqr(A.tocsr(), b)
    offsets = result[0]
    return offsets