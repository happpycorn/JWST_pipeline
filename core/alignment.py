import gc
import sys
import warnings
import numpy as np
from pathlib import Path
from scipy.ndimage import binary_fill_holes, shift as scipy_shift

from astropy.io import fits
from astropy.convolution import Gaussian2DKernel, interpolate_replace_nans

from reproject import reproject_interp
from reproject.mosaicking import find_optimal_celestial_wcs

# 引入相位比對演算法
from skimage.registration import phase_cross_correlation

# 🔍 神奇導航補丁
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

try:
    from config import ROOT_DIR, GAUSSIAN_KERNEL_STDDEV
except ImportError:
    ROOT_DIR = Path("./")
    GAUSSIAN_KERNEL_STDDEV = 5

def _fix_nans_and_edges(aligned_data, footprint, stddev=GAUSSIAN_KERNEL_STDDEV):
    """修補影像內部因 WCS 扭曲或壞畫素產生的 NaN 破洞"""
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

def _calculate_and_apply_shift(ref_data, moving_data):
    """
    💎 核心：使用相位相關 (PCC) 計算整圖輪廓的偏移，並妥善處理 NaN
    """
    print("    🧠 啟動全圖輪廓相位比對 (Phase Cross-Correlation)...")
    
    # 1. 處理 NaN 陷阱：將 NaN 補 0 避免傅立葉轉換崩潰
    ref_calc = np.nan_to_num(ref_data, nan=0.0)
    mov_calc = np.nan_to_num(moving_data, nan=0.0)

    # 建立遮罩：告訴演算法「哪裡是真實的資料，哪裡是補 0 的邊界」
    ref_mask = ~np.isnan(ref_data)
    mov_mask = ~np.isnan(moving_data)

    # 2. 計算像素偏移量
    try:
        # 使用 skimage 高階的遮罩比對，支援 1/10 像素 (upsample_factor=10) 精準度
        shift_val, error, diffphase = phase_cross_correlation(
            ref_calc, mov_calc,
            reference_mask=ref_mask, moving_mask=mov_mask,
            upsample_factor=10
        )
    except TypeError:
        # 相容較舊版的 scikit-image
        print("    ⚠️ skimage 版本較舊，未套用遮罩，可能會受邊界些微影響。")
        shift_val, error, diffphase = phase_cross_correlation(
            ref_calc, mov_calc, upsample_factor=10
        )

    print(f"    📏 算出輪廓殘差偏移量: Y 軸 {shift_val[0]:.2f}, X 軸 {shift_val[1]:.2f} pixels")

    # 3. 套用偏移：將移動影像對齊，推移產生的空白處填入 NaN (cval=np.nan)
    print("    推移影像中...")
    aligned_moving_data = scipy_shift(moving_data, shift_val, cval=np.nan, order=3)

    # 稍微修正 footprint，把推移後變成 NaN 的地方標記為 0
    new_footprint = (~np.isnan(aligned_moving_data)).astype(float)
    
    return aligned_moving_data, new_footprint

def run_alignment(target: str):
    target_path = Path(ROOT_DIR) / target
    fits_files = list(target_path.rglob("04_stage3/*_i2d.fits"))
    if not fits_files: return False

    output_dir = target_path / "05_Aligned"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"🎯 找到 {len(fits_files)} 個波段，計算全局畫布...")

    hduls = [fits.open(f) for f in fits_files]
    sci_hdus = [h['SCI'] if 'SCI' in h else (h[1] if len(h)>1 else h[0]) for h in hduls]
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        synth_wcs, synth_shape = find_optimal_celestial_wcs(sci_hdus)
    
    for hdul in hduls: hdul.close()

    reference_data = None # 第一張圖將作為基準

    for f in fits_files:
        filter_name = f.parent.parent.name
        print(f"\n🔄 處理波段 [{filter_name}]...")
        out_filename = output_dir / f"aligned_{filter_name}.fits"

        with fits.open(f) as hdul:
            ext = 'SCI' if 'SCI' in hdul else 0
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                print("  -> 第一階：WCS 物理投影...")
                aligned_data, footprint = reproject_interp(
                    hdul[ext], synth_wcs, shape_out=synth_shape, return_footprint=True
                )

        # ---------------------------------------------------------
        # ⭐️ 第二階：PCC 輪廓精對齊
        if reference_data is None:
            print("  📌 將此波段設為基準參考星圖 (Reference Image)")
            reference_data = aligned_data.copy()
        else:
            aligned_data, footprint = _calculate_and_apply_shift(reference_data, aligned_data)
        # ---------------------------------------------------------

        print("  -> 邊緣清理與壞點修復...")
        clean_data = _fix_nans_and_edges(aligned_data, footprint)
        
        new_header = synth_wcs.to_header()
        with fits.open(f) as hdul:
            for key in ['INSTRUME', 'FILTER', 'DETECTOR', 'EFFEXPTM']:
                if key in hdul[0].header: # type: ignore
                    new_header[key] = hdul[0].header[key] # type: ignore

        fits.writeto(out_filename, clean_data, new_header, overwrite=True)
        print(f"  💾 儲存成功: {out_filename.name}")

        del aligned_data, footprint, clean_data
        gc.collect()

    print(f"\n🎉 {target} 全波段輪廓對齊完畢！")
    return True