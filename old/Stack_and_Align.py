import os
import glob
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from reproject import reproject_interp # 若需要更高精度可換成 reproject_exact
from reproject.mosaicking import find_optimal_celestial_wcs

def stack_and_align_folders(parent_dir, output_dir):
    """
    parent_dir: 包含多個子資料夾的母資料夾路徑
    output_dir: 最終輸出對齊影像的資料夾
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 取得 parent_dir 下所有的子資料夾
    folders = [f.path for f in os.scandir(parent_dir) if f.is_dir()]
    
    if not folders:
        print("❌ 找不到任何子資料夾！請確認路徑。")
        return

    stacked_fits_list = []
    
    print("=== 階段 1：各資料夾內部疊合 ===")
    for folder in folders:
        folder_name = os.path.basename(folder)
        fits_files = glob.glob(os.path.join(folder, "*.fits"))
        
        if not fits_files:
            print(f"⚠️ {folder_name} 內沒有 FITS 檔，已跳過。")
            continue
            
        print(f"📦 處理資料夾: {folder_name} (共 {len(fits_files)} 個檔案)...")
        
        data_list = []
        header = None
        
        # 讀取資料夾內所有影像
        for f in fits_files:
            with fits.open(f) as hdul:
                data_list.append(hdul[0].data)
                if header is None:
                    header = hdul[0].header.copy() # 保留第一張的 Header
                    
        # 轉換為 3D 陣列並沿著第 0 軸取中位數疊合 (Median Combine)
        stacked_data = np.nanmedian(np.array(data_list), axis=0)
        
        # 暫存疊合後的檔案
        stacked_out_path = os.path.join(output_dir, f"{folder_name}_stacked_temp.fits")
        fits.writeto(stacked_out_path, stacked_data, header, overwrite=True)
        stacked_fits_list.append(stacked_out_path)

    print("\n=== 階段 2：跨資料夾影像最終對齊 ===")
    input_data = []
    
    # 讀取剛才疊合好的所有 Master 影像
    for f in stacked_fits_list:
        with fits.open(f) as hdul:
            input_data.append((hdul[0].data, WCS(hdul[0].header)))
            
    # 計算涵蓋所有疊合影像的共同最佳 WCS 畫布
    print("🗺️ 正在計算最佳全局 Master WCS...")
    wcs_out, shape_out = find_optimal_celestial_wcs(input_data)
    header_out = wcs_out.to_header()
    
    # 將每一張疊合影像投影到全局畫布上
    for i, (data, wcs_in) in enumerate(input_data):
        # 從暫存檔名還原原本的資料夾名稱
        folder_name = os.path.basename(stacked_fits_list[i]).replace("_stacked_temp.fits", "")
        print(f"🎯 正在對齊並投影: {folder_name} ...")
        
        # 進行投影 (這裡預設用 reproject_interp 加快速度)
        projected_data, _ = reproject_interp((data, wcs_in), wcs_out, shape_out=shape_out)
        
        # 儲存最終對齊好的檔案
        final_out_path = os.path.join(output_dir, f"{folder_name}_final_aligned.fits")
        fits.writeto(final_out_path, projected_data, header_out, overwrite=True)
        
        # (選擇性) 刪除階段 1 的暫存疊合檔，保持資料夾乾淨
        os.remove(stacked_fits_list[i])
        
    print(f"\n✨ 全部處理完成！各資料夾的疊合對齊影像已儲存至: {output_dir}")

# 使用範例：
# stack_and_align_folders("你的分類資料夾母路徑", "最後要輸出的資料夾路徑")