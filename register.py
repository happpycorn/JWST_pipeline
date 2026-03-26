import warnings
import numpy as np
from pathlib import Path
from astropy.io import fits
from reproject import reproject_interp
from scipy.ndimage import binary_fill_holes
from astropy.convolution import Gaussian2DKernel, interpolate_replace_nans

def fix_nans_and_edges(aligned_data, footprint, stddev=5):
    footprint_mask = footprint > 0.5
    solid_footprint = binary_fill_holes(footprint_mask)
    internal_nans = solid_footprint & np.isnan(aligned_data)
    nan_count = np.sum(internal_nans)
    
    if nan_count > 0:
        print(f"  💉 偵測到 {nan_count} 個內部壞點，啟動高斯修復...")
        temp_data = aligned_data.copy()
        temp_data[~footprint_mask] = 0.0 
        temp_data[internal_nans] = np.nan 

        kernel = Gaussian2DKernel(x_stddev=stddev)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fixed_data = interpolate_replace_nans(temp_data, kernel)
        
        aligned_data[internal_nans] = fixed_data[internal_nans]
    
    # 將圖片邊緣之外的無效背景 NaN 全部強制設為 0.0，防止 Siril 崩潰
    aligned_data[~solid_footprint] = 0.0
    aligned_data = np.nan_to_num(aligned_data, nan=0.0)
    
    return aligned_data

def align_and_repair_jwst(ref_file, target_files, output_dir):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"🎯 讀取基準 WCS 網格: {ref_file.name}")
    with fits.open(ref_file) as hdul_ref:
        # JWST 成品圖的資料通常在 'SCI' extension
        ext = 'SCI' if 'SCI' in hdul_ref else 0
        ref_header = hdul_ref[ext].header
        ref_shape = hdul_ref[ext].data.shape

        # 順手幫基準圖自己也解毒一下存起來
        print("  -> 正在修復基準圖並存檔...")
        ref_data = hdul_ref[ext].data
        # 基準圖沒有 footprint，直接用大於 0 的地方當 mask
        ref_footprint = np.ones_like(ref_data)
        ref_footprint[np.isnan(ref_data)] = 0
        clean_ref_data = fix_nans_and_edges(ref_data, ref_footprint)
        
        fits.writeto(out_path / f"aligned_{ref_file.name}", clean_ref_data, ref_header, overwrite=True)

    # 依序處理其他目標波段
    for target in target_files:
        print(f"\n🔄 正在投影與修復: {target.name}")
        with fits.open(target) as hdul_target:
            t_ext = 'SCI' if 'SCI' in hdul_target else 0
            
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                print("  -> 執行 WCS 絕對座標投影 (這步較吃效能，請稍候)...")
                aligned_data, footprint = reproject_interp(
                    hdul_target[t_ext], ref_header, shape_out=ref_shape
                )
            
            clean_data = fix_nans_and_edges(aligned_data, footprint)
            
            out_filename = out_path / f"aligned_{target.name}"
            fits.writeto(out_filename, clean_data, ref_header, overwrite=True)
            print(f"  ✅ 完成儲存: {out_filename.name}")

# ==========================================
# 執行區塊
# ==========================================
if __name__ == "__main__":
    base_dir = Path("/mnt/c/Users/happp/Documents/JWST/NGC4781/I2D")
    output_folder = base_dir / "Siril_Ready"
    
    print(f"🔍 正在掃描 {base_dir.name} 底下的所有成品圖...")
    
    all_fits = list(base_dir.rglob("*.fits"))
    all_fits = [f for f in all_fits if output_folder.name not in f.parts]

    if not all_fits:
        print("❌ 找不到任何 _i2d.fits 檔案，請確認 JWST 管線有成功跑完！")
    else:
        print(f"✅ 總共找到 {len(all_fits)} 個波段檔案！")
        ref_keyword = "F150W"
        try:
            reference = next(f for f in all_fits if ref_keyword in f.name)
        except StopIteration:
            reference = all_fits[0]
            print(f"⚠️ 找不到 {ref_keyword}，將自動使用 {reference.name} 作為基準圖。")

        targets = [f for f in all_fits if f != reference]
        align_and_repair_jwst(reference, targets, output_folder)
        
        print("\nFinish!")