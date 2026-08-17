import gc
import sys
import warnings
import numpy as np
from pathlib import Path
from scipy.ndimage import binary_fill_holes

from astropy.io import fits
from astropy.convolution import Gaussian2DKernel, interpolate_replace_nans
from astropy.stats import sigma_clipped_stats

from reproject import reproject_interp
from reproject.mosaicking import find_optimal_celestial_wcs

import astroalign as aa
from photutils.detection import DAOStarFinder

# 🔍 神奇導航補丁
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

try:
    from config import (
        ROOT_DIR, GAUSSIAN_KERNEL_STDDEV,
        ALIGNMENT_DETECT_SIGMA, ALIGNMENT_DETECT_SIGMA_RELAXED,
        ALIGNMENT_FWHM_PIX, ALIGNMENT_MIN_SOURCES,
        ALIGNMENT_MAX_CONTROL_POINTS,
    )
except ImportError:
    ROOT_DIR = Path("./")
    GAUSSIAN_KERNEL_STDDEV = 5
    ALIGNMENT_DETECT_SIGMA = 5.0
    ALIGNMENT_DETECT_SIGMA_RELAXED = 2.5
    ALIGNMENT_FWHM_PIX = 3.0
    ALIGNMENT_MIN_SOURCES = 4
    ALIGNMENT_MAX_CONTROL_POINTS = 200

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

def _detect_sources(data, sigma=ALIGNMENT_DETECT_SIGMA, fwhm=ALIGNMENT_FWHM_PIX,
                     max_sources=ALIGNMENT_MAX_CONTROL_POINTS):
    """
    用 DAOStarFinder 在給定的統計門檻下偵星，回傳依亮度排序的 (x, y) 座標陣列。
    偵測失敗或找不到星點時回傳空陣列，不丟例外。
    """
    try:
        mean, median, std = sigma_clipped_stats(data, sigma=3.0, maxiters=5)
        finder = DAOStarFinder(fwhm=fwhm, threshold=sigma * std)
        sources = finder(data - median)
    except Exception as e:
        print(f"    ⚠️ 偵星時發生錯誤: {e}")
        return np.empty((0, 2))

    if sources is None or len(sources) == 0:
        return np.empty((0, 2))

    sources.sort('flux', reverse=True)
    if len(sources) > max_sources:
        sources = sources[:max_sources]

    return np.column_stack((sources['xcentroid'], sources['ycentroid']))


def _calculate_and_apply_shift(ref_data, moving_data):
    """
    💎 核心：兩層 fallback 的跨波段精對齊 (photutils 明確偵星 + astroalign 特徵匹配)
    標準門檻 → 寬容門檻 依序嘗試，找不到足夠可信的星點匹配就放棄精對齊並大聲警告，
    不套用未經驗證的猜測位移。

    （原本這裡還有第三層全圖相位相關 (PCC) 保底方案，但 PCC 是拿整張圖的像素分佈
    做結構比對，前提是兩張圖在同一位置長得像 —— 這對跨濾鏡瀰漫星雲資料不成立
    （不同濾鏡看到的物理結構本來就不同），且 PCC 沒有可信度指標可用來分辨「找到
    真實偏移」還是「雜訊裡矇到的偽峰值」，實測下來不可靠，已移除。）
    """
    print("    🌟 啟動星點幾何特徵比對 (Astroalign)...")

    # Astroalign 在偵星/比對時對 NaN 很敏感，這裡用中位數填補避免產生銳利的人工邊緣
    ref_median = np.nanmedian(ref_data)
    mov_median = np.nanmedian(moving_data)
    ref_calc = np.nan_to_num(ref_data, nan=ref_median)
    mov_calc = np.nan_to_num(moving_data, nan=mov_median)

    # --- 第一、二層：standard → relaxed 兩種門檻各嘗試一次 ---
    for tier_name, sigma in [("標準", ALIGNMENT_DETECT_SIGMA),
                              ("寬容", ALIGNMENT_DETECT_SIGMA_RELAXED)]:
        ref_sources = _detect_sources(ref_calc, sigma=sigma)
        mov_sources = _detect_sources(mov_calc, sigma=sigma)
        print(f"    🔭 [{tier_name}門檻 σ={sigma}] 偵測到 {len(ref_sources)} 個參考星點 / "
              f"{len(mov_sources)} 個目標星點")

        if len(ref_sources) < ALIGNMENT_MIN_SOURCES or len(mov_sources) < ALIGNMENT_MIN_SOURCES:
            continue

        try:
            transf, _ = aa.find_transform(mov_sources, ref_sources)
            shift_x, shift_y = transf.translation
            print(f"    📏 成功匹配星點！算出真實偏移量: Y 軸 {shift_y:.2f}, X 軸 {shift_x:.2f} pixels")

            print("    推移影像中...")
            aligned_moving_data, _ = aa.apply_transform(
                transf, moving_data, ref_data, fill_value=np.nan
            )
            new_footprint = (~np.isnan(aligned_moving_data)).astype(float)
            return aligned_moving_data, new_footprint

        except aa.MaxIterError:
            print(f"    ⚠️ [{tier_name}門檻] 星點數量足夠但無法收斂匹配，嘗試下一層...")
            continue
        except Exception as e:
            print(f"    ⚠️ [{tier_name}門檻] Astroalign 發生未預期錯誤: {e}，嘗試下一層...")
            continue

    # 兩層門檻都找不到足夠可信的星點匹配 —— 不亂猜，直接沿用原始 WCS 投影結果並大聲警告
    print("    ❌ WARNING：標準與寬容門檻皆找不到可信的星點匹配，此波段將不會被精對齊，"
          "直接沿用原始 WCS 投影結果！")
    new_footprint = (~np.isnan(moving_data)).astype(float)
    return moving_data, new_footprint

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

    # 這個畫布是所有波段的聯集，解析度取最細的那個 (NIRCam SW 0.031"/px)，
    # 所以會比任何單一波段都大 —— 印出來才知道後面每張 reproject 要吃多少記憶體。
    print(f"📏 全局畫布尺寸: {synth_shape[1]} x {synth_shape[0]} 像素 "
          f"({synth_shape[0] * synth_shape[1] / 1e6:.0f} Mpix，float64 單張約 "
          f"{synth_shape[0] * synth_shape[1] * 8 / 2**30:.1f} GiB)")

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
        # ⭐️ 第二階：星點特徵精對齊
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