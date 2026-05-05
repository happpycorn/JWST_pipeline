import warnings
import numpy as np
from astropy.io import fits
from astropy.stats import mad_std
from astropy.wcs import WCS
import os
from reproject import reproject_interp
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import lsqr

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

def calc_overlap_diff(slice_A, slice_B):
    """計算 B 相對於 A 的平均亮度差異 (B - A)"""
    # 將 B 投影到 A 的 WCS 和形狀上
    coord_A = slice_A['wcs'].calc_footprint(axes=slice_A['data'].shape)
    coord_B = slice_B['wcs'].calc_footprint(axes=slice_B['data'].shape)
    
    # 取得 RA (經度) 與 Dec (緯度) 的極值
    min_ra_A, max_ra_A = np.min(coord_A[:, 0]), np.max(coord_A[:, 0])
    min_dec_A, max_dec_A = np.min(coord_A[:, 1]), np.max(coord_A[:, 1])
    
    min_ra_B, max_ra_B = np.min(coord_B[:, 0]), np.max(coord_B[:, 0])
    min_dec_B, max_dec_B = np.min(coord_B[:, 1]), np.max(coord_B[:, 1])
    
    # 判斷兩個矩形邊界框是否有重疊
    overlap_ra = (min_ra_A <= max_ra_B) and (max_ra_A >= min_ra_B)
    overlap_dec = (min_dec_A <= max_dec_B) and (max_dec_A >= min_dec_B)
    
    # 如果 RA 或 Dec 其中一個沒有重疊，代表兩張圖在天上根本碰不到
    if not (overlap_ra and overlap_dec):
        return None  # 直接退出，省下幾十秒的重投影時間！
    
    array_B_projected, _ = reproject_interp(
        (slice_B['data'], slice_B['wcs']), 
        slice_A['wcs'], 
        shape_out=slice_A['data'].shape
    )
    
    # 找出兩者都有有效數值（非 NaN）的重疊區域
    overlap_mask = ~np.isnan(slice_A['data']) & ~np.isnan(array_B_projected)
    
    if np.sum(overlap_mask) < 100: # 重疊像素太少則忽略
        return None 
        
    # 計算重疊區域的亮度差中位數 (使用中位數可排除宇宙射線或星體影響)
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