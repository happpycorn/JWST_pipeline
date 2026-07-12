import os
import glob
import warnings
import numpy as np
from pathlib import Path
from tqdm import tqdm
from astropy.io import fits

from jwst.associations.asn_from_list import asn_from_list
from jwst.pipeline import Image3Pipeline
from jwst import datamodels

from reproject import reproject_interp
from reproject.mosaicking import find_optimal_celestial_wcs

import logging
logging.getLogger("stpipe").setLevel(logging.ERROR)

try:
    from config import ROOT_DIR, TWEAKREG_ABS_REFCAT, TWEAKREG_SNR_THRESHOLD, TWEAKREG_MINOBJ, TWEAKREG_SEARCHRAD
except ImportError:
    ROOT_DIR = Path("./")
    TWEAKREG_ABS_REFCAT = 'GAIADR3'
    TWEAKREG_SNR_THRESHOLD = 5.0
    TWEAKREG_MINOBJ = 5
    TWEAKREG_SEARCHRAD = 5.0

def _run_forgiving_tweakreg(asn_path: str, output_dir: str):
    """
    執行寬容模式的 TweakReg，專門對付星點暗弱的深空或星系影像。
    """
    print("    🎯 啟動 TweakReg 座標校準 (寬容模式)...")
    pipe3 = Image3Pipeline()
    pipe3.output_dir = output_dir # type: ignore
    pipe3.save_results = True           
    
    # 開啟 TweakReg 並套用寬容參數
    pipe3.tweakreg.skip = False         # type: ignore
    pipe3.tweakreg.save_results = True    # type: ignore
    pipe3.tweakreg.abs_refcat = TWEAKREG_ABS_REFCAT # type: ignore
    pipe3.tweakreg.snr_threshold = TWEAKREG_SNR_THRESHOLD    # type: ignore
    pipe3.tweakreg.minobj = TWEAKREG_MINOBJ             # type: ignore
    pipe3.tweakreg.searchrad = TWEAKREG_SEARCHRAD        # type: ignore
    pipe3.tweakreg.fitgeometry = 'shift'  # 僅允許平移，避免旋轉發散# type: ignore
    
    # 關閉其他官方疊合步驟，我們等一下自己做
    pipe3.outlier_detection.skip = True    # type: ignore
    pipe3.skymatch.skip = True           # type: ignore
    pipe3.resample.skip = True           # type: ignore
    pipe3.source_catalog.skip = True     # type: ignore
    
    pipe3.run(asn_path) # type: ignore

def _custom_median_coadd(tweakreg_files: list, output_path: str):
    """
    自定義疊合引擎：讀取真實 GWCS，投影至共同畫布，並進行中位數壓平疊合。
    """
    if not tweakreg_files:
        print("    ❌ 找不到 _tweakreg.fits 檔案，疊合中止。")
        return

    print(f"    🗺️ 正在計算 {len(tweakreg_files)} 張影像的最佳 Master WCS 畫布...")
    input_data = []
    
    # 1. 使用 jwst.datamodels 讀取真實的非線性 WCS (GWCS)
    for f in tweakreg_files:
        with datamodels.open(f) as model:
            # JWST 的真實 WCS 藏在 meta.wcs 裡
            data = model.data.copy()
            gwcs = model.meta.wcs
            input_data.append((data, gwcs))

    # 2. 計算全局畫布
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wcs_out, shape_out = find_optimal_celestial_wcs(input_data)
    
    print(f"    📏 畫布尺寸: {shape_out[1]} x {shape_out[0]} 像素")
    print("    ✨ 執行無損投影與中位數疊合...")

    reprojected_cubes = []
    
    # 3. 暴力投影：將每一張圖拉伸、旋轉到 Master 畫布上
    for data, wcs_slice in tqdm(input_data, desc="    [投影進度]", leave=False):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            projected_data, _ = reproject_interp(
                (data, wcs_slice), 
                wcs_out, 
                shape_out=shape_out
            )
        reprojected_cubes.append(projected_data)

    # 4. 中位數壓平 (Median Combine)
    stacked_cube = np.array(reprojected_cubes)
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        # 沿著 Z 軸取中位數，完美消滅極亮宇宙射線與飛機軌跡
        array_final = np.nanmedian(stacked_cube, axis=0)

    # 重建有效訊號遮罩 (把全空的區域設回 NaN，讓邊界乾淨)
    footprint_final = np.sum(~np.isnan(stacked_cube), axis=0) > 0
    array_final[~footprint_final] = np.nan

    # 5. 儲存結果
    header_out = wcs_out.to_header()
    fits.writeto(output_path, array_final, header_out, overwrite=True)
    print(f"    💾 高品質疊合影像已儲存至: {Path(output_path).name}")


def run_stage_3(target: str, task: dict):
    """
    Stage 3 總管：建立關聯表 -> WCS 對齊 -> 投影疊合
    """
    filt = task.get("filter", "Unknown")
    base_dir = Path(ROOT_DIR) / target / filt
    
    s2_dir = base_dir / "03_stage2"
    s3_dir = base_dir / "04_stage3"
    s3_dir.mkdir(parents=True, exist_ok=True)
    
    final_output_path = str(s3_dir / f"{target}_{filt}_final_i2d.fits")
    
    if os.path.exists(final_output_path):
        print(f"  ⏭️ {filt} 的 Stage 3 疊合影像已存在，跳過。")
        return

    print(f"  🧩 啟動 Stage 3 疊合引擎: 波段 [{filt}]")
    
    # 1. 抓取 S2 的檔案並建立關聯表 (Association)
    cal_files = glob.glob(str(s2_dir / "*_cal.fits"))
    if not cal_files:
        print(f"    ⚠️ 在 {s2_dir} 找不到 _cal.fits 檔案。")
        return
        
    asn_filename = "l3_asn.json"
    asn_path = str(s2_dir / asn_filename)
    
    asn = asn_from_list(cal_files, product_name=f"{target}_{filt}_final")
    with open(asn_path, 'w') as f:
        _, serialized = asn.dump()
        f.write(serialized)

    # 2. 執行 WCS 校準
    _run_forgiving_tweakreg(asn_path, str(s3_dir))
    
    # 3. 執行疊合
    tweakreg_files = glob.glob(str(s3_dir / "*_tweakreg.fits"))
    _custom_median_coadd(tweakreg_files, final_output_path)