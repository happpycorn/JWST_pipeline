import os
import glob
import warnings
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.convolution import Gaussian2DKernel, interpolate_replace_nans
from scipy.ndimage import binary_fill_holes
from reproject import reproject_interp
from reproject.mosaicking import find_optimal_celestial_wcs

def _fixNansAndEdges(aligned_data, footprint, stddev=5):
    """
    修復影像內部壞點與 NaN 破洞
    """
    footprint_mask = footprint > 0.5
    solid_footprint = binary_fill_holes(footprint_mask)
    internal_nans = solid_footprint & np.isnan(aligned_data)
    nan_count = np.sum(internal_nans)
    
    if nan_count > 0:
        print(f"    💉 偵測到 {nan_count} 個內部壞點，啟動高斯修復...")
        temp_data = aligned_data.copy()
        temp_data[~footprint_mask] = 0.0 
        temp_data[internal_nans] = np.nan 

        kernel = Gaussian2DKernel(x_stddev=stddev)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fixed_data = interpolate_replace_nans(temp_data, kernel)
        
        aligned_data[internal_nans] = fixed_data[internal_nans]

    aligned_data[~solid_footprint] = 0.0 # type: ignore
    aligned_data = np.nan_to_num(aligned_data, nan=0.0)
    
    return aligned_data

def stack_and_align_folders(parent_dir, output_dir):
    """
    parent_dir: 包含多個(巢狀)子資料夾的母資料夾路徑
    output_dir: 最終輸出對齊影像的資料夾
    """
    os.makedirs(output_dir, exist_ok=True)
    stacked_fits_list = []
    
    print("=== 階段 1：巢狀資料夾掃描與內部疊合 ===")
    
    # 🌟 修改 1：使用 os.walk 深入尋找每一個包含 .fits 的子資料夾
    for root, dirs, files in os.walk(parent_dir):
        fits_files = glob.glob(os.path.join(root, "*.fits"))
        
        if not fits_files:
            continue  # 如果這個層級沒有 fits 檔就跳過往下找
            
        # 取得相對於 parent_dir 的路徑，並將斜線換成底線作為識別名稱
        rel_path = os.path.relpath(root, parent_dir)
        group_name = rel_path.replace(os.sep, "_")
        if group_name == ".": 
            group_name = "root_level"
            
        print(f"📦 處理群組: {group_name} (共 {len(fits_files)} 個檔案)...")
        
        data_list = []
        header = None
        
        for f in fits_files:
            with fits.open(f) as hdul:
                data_list.append(hdul[0].data)
                if header is None:
                    header = hdul[0].header.copy()
                    
        # 進行中位數疊合
        stacked_data = np.nanmedian(np.array(data_list), axis=0)
        
        # 暫存疊合後的檔案，使用 group_name 確保檔名不衝突
        stacked_out_path = os.path.join(output_dir, f"{group_name}_stacked_temp.fits")
        fits.writeto(stacked_out_path, stacked_data, header, overwrite=True)
        stacked_fits_list.append(stacked_out_path)

    if not stacked_fits_list:
        print("❌ 在所有資料夾中都找不到 FITS 檔！請確認母資料夾路徑。")
        return

    print("\n=== 階段 2：跨資料夾影像最終對齊與修補 ===")
    input_data = []
    
    for f in stacked_fits_list:
        with fits.open(f) as hdul:
            input_data.append((hdul[0].data, WCS(hdul[0].header)))
            
    print("🗺️ 正在計算最佳全局 Master WCS...")
    wcs_out, shape_out = find_optimal_celestial_wcs(input_data)
    header_out = wcs_out.to_header()
    
    for i, (data, wcs_in) in enumerate(input_data):
        group_name = os.path.basename(stacked_fits_list[i]).replace("_stacked_temp.fits", "")
        print(f"🎯 正在對齊並投影: {group_name} ...")
        
        # 🌟 修改 2：取得 projected_data 與 footprint，這正是修補程式需要的
        projected_data, footprint = reproject_interp((data, wcs_in), wcs_out, shape_out=shape_out)
        
        # 🌟 修改 3：套用破洞修補與邊緣清理程式
        cleaned_data = _fixNansAndEdges(projected_data, footprint, stddev=5)
        
        final_out_path = os.path.join(output_dir, f"{group_name}_final_aligned.fits")
        fits.writeto(final_out_path, cleaned_data, header_out, overwrite=True)
        
        # (選擇性) 可以在此加入刪除暫存檔的程式碼
        # os.remove(stacked_fits_list[i])
        
    print(f"\n✨ 全部處理完成！疊合、對齊與修補好的影像已儲存至: {output_dir}")

# 執行指令維持不變
stack_and_align_folders("/mnt/c/Users/happp/Documents/JWST/SN2024ggi/Raw", "/mnt/c/Users/happp/Documents/JWST/SN2024ggi/Final")