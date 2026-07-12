import os
import glob
import logging
import warnings
import numpy as np
from tqdm import tqdm
from yaml import warnings

from old.Utilities import destripe_1f_noise, split_nircam_image, calc_overlap_diff, solve_global_offsets, read_and_mask_image

from astropy.units import arcmin as u_arcmin
from astropy.coordinates import SkyCoord
from astropy.io import fits

import astroquery
from astroquery.mast import Observations

from jwst.associations.asn_from_list import asn_from_list
from jwst.pipeline import Detector1Pipeline, Image2Pipeline, Image3Pipeline

from reproject.mosaicking import find_optimal_celestial_wcs, reproject_and_coadd
from reproject import reproject_interp, reproject_exact

os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"

logging.getLogger("stpipe").setLevel(logging.ERROR)
logging.getLogger("jwst").setLevel(logging.ERROR)

astroquery.mast.Conf.download_progress = False # type: ignore

ROOT_DIR = "/mnt/c/Users/happp/Documents/JWST"

def _qureyData(
    target, instrument, tele_filter, 
    radius_arcmin=3, proposal_id=None, obs_num=None
) -> list:
    try:
        coord = SkyCoord.from_name(target)
    except Exception as e:
        print(f"名稱解析失敗，找不到 {target} 的座標：{e}")
        return []

    query_params = {
        "coordinates": coord,
        "radius": radius_arcmin * u_arcmin,
        "obs_collection": "JWST",
        "instrument_name": instrument,
        "filters": tele_filter
    }

    if proposal_id: query_params["proposal_id"] = proposal_id

    obs_table = Observations.query_criteria(**query_params) # type: ignore

    if len(obs_table) == 0: return []

    products = Observations.get_product_list(obs_table) # type: ignore
    uncal_products = Observations.filter_products(
        products, 
        productSubGroupDescription="UNCAL", 
        extension="fits"
    )

    return uncal_products

def _makeDirs(target, tele_filter) -> dict:
    base_dir = f"{ROOT_DIR}/{target}/{tele_filter}"
    dirs = {
        "raw": os.path.join(base_dir, "01_raw"),
        "s1":  os.path.join(base_dir, "02_stage1"),
        "s2":  os.path.join(base_dir, "03_stage2"),
        "s3":  os.path.join(base_dir, "04_stage3")
    }
    for d in dirs.values(): os.makedirs(d, exist_ok=True)
    return dirs

def _processSingleExposure(f, dirs, instrument, pbar) -> None:
    filename = os.path.basename(f)
    rate_file_path = os.path.join(dirs["s1"], filename.replace("_uncal.fits", "_rate.fits"))
    cal_file_path  = os.path.join(dirs["s2"], filename.replace("_uncal.fits", "_cal.fits"))
    
    if os.path.exists(cal_file_path):
        pbar.set_postfix(file=filename[-15:], step="已完成 S2 (略過)")
        pbar.update(1)
        return
    
    if not os.path.exists(rate_file_path):
        pbar.set_postfix(file=filename[-15:], step="Stage 1")
        pipe1 = Detector1Pipeline()
        pipe1.output_dir = dirs["s1"] # type: ignore
        pipe1.save_results = True
        pipe1.jump.maximum_cores = 'none' # type: ignore
        pipe1.run(f)
    else:
        pbar.set_postfix(file=filename[-15:], step="讀取已存在 S1")

    if instrument == "NIRCAM/IMAGE":
        pbar.set_postfix(file=filename[-15:], step="1/f 校正")
        destripe_1f_noise(rate_file_path)
    
    # 4. 執行 Stage 2
    pbar.set_postfix(file=filename[-15:], step="Stage 2")
    pipe2 = Image2Pipeline()
    pipe2.output_dir = dirs["s2"] # type: ignore
    pipe2.save_results = True
    pipe2.run(rate_file_path)
    
    pbar.update(1)

def _processLevel3(dirs, target, tele_filter) -> None:
    final_output_path = os.path.join(dirs["s3"], f"{target}_{tele_filter}_final_i2d.fits")
    if os.path.exists(final_output_path): return

    asn_filename = "l3_asn.json"
    asn_path = os.path.join(dirs["s2"], asn_filename)
    cal_files = glob.glob(os.path.join(dirs["s2"], "*_cal.fits"))

    asn = asn_from_list(cal_files, product_name=f"{target}_{tele_filter}_final")
    with open(asn_path, 'w') as f:
        _, serialized = asn.dump()
        f.write(serialized)

    print(f"啟動 Stage 3 疊合：{tele_filter}...")
    pipe3 = Image3Pipeline()
    pipe3.output_dir = dirs["s3"]       # type: ignore
    pipe3.save_results = True
    pipe3.skymatch.skip = False         # type: ignore         
    pipe3.skymatch.skymethod = 'match'  # type: ignore    
    pipe3.skymatch.match_down = True    # type: ignore
    pipe3.skymatch.subtract = False     # type: ignore
    pipe3.source_catalog.skip = True    # type: ignore
    pipe3.run(asn_path)                 # type: ignore

def _run_official_pipeline_full(dirs, target, tele_filter) -> None:
    # 🌟 暫時把官方 Log 打開，讓我們看清楚發生什麼事
    logging.getLogger("stpipe").setLevel(logging.INFO)
    
    asn_filename = "l3_asn.json"
    asn_path = os.path.join(dirs["s2"], asn_filename)
    cal_files = glob.glob(os.path.join(dirs["s2"], "*_cal.fits"))
    
    if not cal_files:
        print(f"❌ 找不到任何 _cal.fits，請確認 Stage 2 有成功執行。")
        return

    asn = asn_from_list(cal_files, product_name=f"{target}_{tele_filter}_final")
    with open(asn_path, 'w') as f:
        _, serialized = asn.dump()
        f.write(serialized)

    print(f"\n✨ 啟動官方 Stage 3 完整管線... 波段: {tele_filter}")
    pipe3 = Image3Pipeline()
    pipe3.output_dir = dirs["s3"]       
    
    # 🌟 【關鍵修復】加上全域存檔，否則 _i2d.fits 絕對不會生出來
    pipe3.save_results = True           
    
    # 1. 開啟 TweakReg
    pipe3.tweakreg.skip = False         
    pipe3.tweakreg.save_results = True    
    pipe3.tweakreg.abs_refcat = 'GAIADR3' 
    pipe3.tweakreg.snr_threshold = 100.0  
    pipe3.tweakreg.minobj = 3             
    pipe3.tweakreg.searchrad = 2.0        
    pipe3.tweakreg.fitgeometry = 'shift'  
    
    # 2. 保持關閉宇宙射線偵測
    pipe3.outlier_detection.skip = True    
    
    # 3. 開啟官方後續疊合步驟
    pipe3.skymatch.skip = False          
    pipe3.skymatch.skymethod = 'match'
    pipe3.resample.skip = False          
    pipe3.source_catalog.skip = True     
    
    # 執行 Pipeline
    pipe3.run(asn_path) 
    
    # 跑完後，把 Log 關回去以免太吵
    logging.getLogger("stpipe").setLevel(logging.ERROR)

def _run_tweakreg_only(dirs, target, tele_filter) -> None:
    asn_filename = "l3_asn.json"
    asn_path = os.path.join(dirs["s2"], asn_filename)
    cal_files = glob.glob(os.path.join(dirs["s2"], "*_cal.fits"))

    asn = asn_from_list(cal_files, product_name=f"{target}_{tele_filter}_final")
    with open(asn_path, 'w') as f:
        _, serialized = asn.dump()
        f.write(serialized)

    print(f"\n✨ 啟動 TweakReg 座標校準 (寬容模式)... 波段: {tele_filter}")
    pipe3 = Image3Pipeline()
    pipe3.output_dir = dirs["s3"]       
    
    # 1. 開啟 TweakReg
    pipe3.tweakreg.skip = False         
    pipe3.tweakreg.save_results = True    
    
    # --- 【關鍵修改區】針對 MIRI 放寬配對條件 ---
    # 如果 GAIA 找不到，可以嘗試換成 '2MASS' (近紅外線星表，對 MIRI 可能更友善)
    pipe3.tweakreg.abs_refcat = 'GAIADR3' 
    
    # 降低訊噪比門檻，把暗星也抓進來配對 (預設是 10~15)
    pipe3.tweakreg.snr_threshold = 5.0    
    
    # 最低配對數量 (預設通常是 15)。MIRI 畫面太小，降到 4~5 顆星就准許對齊
    pipe3.tweakreg.minobj = 5             
    
    # 搜尋半徑稍微放大 (角秒)，容忍更大的望遠鏡盲指誤差
    pipe3.tweakreg.searchrad = 5.0        
    
    # 因為我們允許極少量的星星配對，算旋轉跟縮放容易讓矩陣發散，所以強迫只算「平移 (shift)」
    pipe3.tweakreg.fitgeometry = 'shift'  
    # --------------------------------------------
    
    # 2. 關閉宇宙射線偵測 (保護 SN2024ggi)
    pipe3.outlier_detection.skip = True    
    
    # 3. 關閉官方後續步驟
    pipe3.skymatch.skip = True           
    pipe3.resample.skip = True           
    pipe3.source_catalog.skip = True     
    
    pipe3.run(asn_path)

def custom_stage3_mosaic(dirs, target, tele_filter):
    final_output_path = os.path.join(dirs["s3"], f"{target}_{tele_filter}_final_i2d.fits")
    if os.path.exists(final_output_path): return
    
    all_slices = []
    slice_names = []  # 🌟 新增：用來追蹤每個影像切塊對應的檔名

    tweakreg_files = glob.glob(os.path.join(dirs["s3"], "*_tweakreg.fits"))
    if not tweakreg_files:
        print(f"❌ 找不到 {tele_filter} 的 _tweakreg.fits 檔案，請檢查 TweakReg 是否成功對齊。")
        return
    
    print("1. 讀取與切分影像...")
    for f in tweakreg_files:
        slices = read_and_mask_image(f)
        all_slices.extend(slices)
        
        # 🌟 新增：為這個檔案產生的每一個切塊建立獨立名稱
        base_name = os.path.basename(f).replace('.fits', '')
        for i in range(len(slices)):
            # 如果一個 fits 檔只有一個切塊，也會被命名為 base_name_slice0.fits
            slice_names.append(f"{base_name}_slice{i}.fits")
            
    print(f"共產生 {len(all_slices)} 個影像切塊。")
    
    print("2. 尋找重疊區域並計算差異 (這可能需要一些時間)...")
    match_records = []

    n_slices = len(all_slices)
    total_iterations = n_slices * (n_slices - 1) // 2
    
    with tqdm(total=total_iterations, desc="計算重疊") as pbar:
        for i in range(n_slices):
            for j in range(i + 1, n_slices):
                diff = calc_overlap_diff(all_slices[i], all_slices[j])
                
                if diff is not None:
                    match_records.append((i, j, diff))
                    
                pbar.update(1)
                
    print("3. 計算全局亮度偏移量...")
    offsets = solve_global_offsets(all_slices, match_records)
    
    input_data = []
    for idx, slc in enumerate(all_slices):
        adjusted_data = slc['data'] - offsets[idx]
        input_data.append((adjusted_data, slc['wcs']))

    # 4. 計算最佳 Master WCS 畫布
    print("4. 計算最佳 Master WCS...")
    wcs_out, shape_out = find_optimal_celestial_wcs(input_data)

    # 5. 暴力投影：將每一塊影像獨立投影到 Master 畫布上，並收集起來
    print("5. 執行個別無損投影...")
    reprojected_cubes = []
    
    for data, wcs_slice in tqdm(input_data, desc="投影進度"):
        # 使用 reproject_interp (較快) 或 reproject_exact (精確但慢)
        projected_data, _ = reproject_exact(
            (data, wcs_slice), 
            wcs_out, 
            shape_out=shape_out
        )
        reprojected_cubes.append(projected_data)

    # ---------------------------------------------------------
    # 🌟 新增：5.5 儲存個別對齊後的影像
    print("5.5 儲存各別對齊後的影像...")
    aligned_dir = os.path.join(dirs["s3"], f"{target}_{tele_filter}_aligned_individuals")
    os.makedirs(aligned_dir, exist_ok=True)
    
    header_out = wcs_out.to_header()
    for name, proj_data in zip(slice_names, reprojected_cubes):
        save_path = os.path.join(aligned_dir, f"aligned_{name}")
        fits.writeto(save_path, proj_data, header_out, overwrite=True)
    print(f"✅ 個別對齊影像已全數儲存至: {aligned_dir}")
    # ---------------------------------------------------------

    # 6. 核心統計：將所有投影好的 2D 影像堆疊成 3D 陣列 (N_slices, Y, X)
    print("6. 進行中位數（Median）壓平疊合...")
    stacked_cube = np.array(reprojected_cubes)
    
    # 沿著數量軸取中位數，這步會直接消滅所有 2-3 像素的極亮宇宙射線
    array_final = np.nanmedian(stacked_cube, axis=0)

    # 重建有效訊號遮罩 (Footprint)
    footprint_final = np.sum(~np.isnan(stacked_cube), axis=0) > 0
    array_final[~footprint_final] = np.nan

    # 7. 儲存最終高品質 FITS
    fits.writeto(final_output_path, array_final, header_out, overwrite=True)
    print(f"✨ 混血管線處理完成！已儲存至: {final_output_path}")

def runPipeline(
    target, instrument, tele_filter, 
    radius_arcmin=3, proposal_id=None, obs_num=None
) -> bool:
    
    uncal_products = _qureyData(target, instrument, tele_filter, radius_arcmin, proposal_id, obs_num)
    if len(uncal_products) == 0: return False

    dirs = _makeDirs(target, tele_filter)

    # Download
    Observations.download_products(uncal_products, download_dir=dirs["raw"], flat=True)
    uncal_files = glob.glob(os.path.join(dirs["raw"], "*_uncal.fits"))

    if not uncal_files: return False

    # Level 1 & 2
    with tqdm(total=len(uncal_files), desc=f"⚙️ {tele_filter} 處理中", leave=False) as pbar:
        for f in uncal_files: _processSingleExposure(f, dirs, instrument, pbar)

    _run_tweakreg_only(dirs, target, tele_filter)
    custom_stage3_mosaic(dirs, target, tele_filter)
    # _run_official_pipeline_full(dirs, target, tele_filter)

    return True