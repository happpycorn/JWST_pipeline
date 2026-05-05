import os
import glob
import logging
from tqdm import tqdm

from Utilities import destripe_1f_noise, split_nircam_image, calc_overlap_diff, solve_global_offsets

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
    radius_arcmin=3, proposal_id=None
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

def custom_stage3_mosaic(dirs, target, tele_filter):
    final_output_path = os.path.join(dirs["s3"], f"{target}_{tele_filter}_final_i2d.fits")
    if os.path.exists(final_output_path): return
    cal_files = glob.glob(os.path.join(dirs["s2"], "*_cal.fits"))
    all_slices = []
    
    print("1. 讀取與切分影像...")
    for f in cal_files:
        all_slices.extend(split_nircam_image(f))
        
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
    
    # 套用偏移量，並準備給 reproject_and_coadd 的輸入格式 [(data, wcs), ...]
    input_data = []
    for idx, slc in enumerate(all_slices):
        adjusted_data = slc['data'] - offsets[idx]
        input_data.append((adjusted_data, slc['wcs']))
        
    print("4. 計算最佳 Master WCS...")
    wcs_out, shape_out = find_optimal_celestial_wcs(input_data)
    
    print("5. 執行最終重投影與疊合...")
    array_final, footprint = reproject_and_coadd(
        input_data, 
        wcs_out, 
        shape_out=shape_out,
        reproject_function=reproject_exact, # 若求精確可改用 reproject_exact，但非常慢
        combine_function='mean'              # 或 'median'，中位數更抗雜訊
    )
    
    # 儲存結果
    final_output_path = os.path.join(dirs["s3"], f"{target}_{tele_filter}_i2d.fits")
    header = wcs_out.to_header()
    fits.writeto(final_output_path, array_final, header, overwrite=True)
    print(f"疊合完成！已儲存至: {final_output_path}")

def runPipeline(
    target, instrument, tele_filter, 
    radius_arcmin=3, proposal_id=None
) -> bool:
    
    uncal_products = _qureyData(target, instrument, tele_filter, radius_arcmin, proposal_id)
    if len(uncal_products) == 0: return False

    dirs = _makeDirs(target, tele_filter)

    # Download
    Observations.download_products(uncal_products, download_dir=dirs["raw"], flat=True)
    uncal_files = glob.glob(os.path.join(dirs["raw"], "*_uncal.fits"))

    if not uncal_files: return False

    # Level 1 & 2
    with tqdm(total=len(uncal_files), desc=f"⚙️ {tele_filter} 處理中", leave=False) as pbar:
        for f in uncal_files: _processSingleExposure(f, dirs, instrument, pbar)

    custom_stage3_mosaic(dirs, target, tele_filter)

    return True