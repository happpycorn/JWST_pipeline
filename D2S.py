import os
import glob
import logging
import warnings
import numpy as np
from tqdm import tqdm

from astropy.units import arcmin as u_arcmin
from astropy.io import fits
from astropy.stats import mad_std
from astropy.coordinates import SkyCoord
from astroquery.mast import Observations

from jwst.associations.asn_from_list import asn_from_list
from jwst.pipeline import Detector1Pipeline, Image2Pipeline, Image3Pipeline

os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"

logging.getLogger("stpipe").setLevel(logging.ERROR)
logging.getLogger("jwst").setLevel(logging.ERROR)

import astroquery
astroquery.mast.Conf.download_progress = False

def destripe_1f_noise(fits_path):
    with fits.open(fits_path, mode='update') as hdul:
        instrument = hdul[0].header.get('INSTRUME', '').strip().upper()
        sci_data = hdul['SCI'].data
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            global_med = np.nanmedian(sci_data)
        
        global_mad = mad_std(sci_data, ignore_nan=True)
        threshold = global_med + 0.5 * global_mad
        bg_mask = sci_data < threshold

        width = sci_data.shape[1]
        num_amps = 1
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

        hdul.flush()
    return fits_path


def d2s_pipeline(target, instrument, tele_filter, radius_arcmin=3, proposal_id=None):
    # --- 1. 先確認是否有資料 ---
    try:
        coord = SkyCoord.from_name(target)
    except Exception as e:
        print(f"名稱解析失敗，找不到 {target} 的座標：{e}")
        return False

    query_params = {
        "coordinates": coord,
        "radius": radius_arcmin * u_arcmin,
        "obs_collection": "JWST",
        "instrument_name": instrument,  # 直接讓伺服器端過濾儀器
        "filters": tele_filter          # 直接讓伺服器端過濾濾鏡
    }

    if proposal_id: query_params["proposal_id"] = proposal_id

    obs_table = Observations.query_criteria(**query_params)
    
    if len(obs_table) == 0: return False

    products = Observations.get_product_list(obs_table)
    uncal_products = Observations.filter_products(
        products, 
        productSubGroupDescription="UNCAL", 
        extension="fits"
    )
    
    if len(uncal_products) == 0: return False

    # --- 2. 有資料才建立資料夾 ---
    base_dir = f"/mnt/c/Users/happp/Documents/JWST/{target}/{tele_filter}"
    dirs = {
        "raw": os.path.join(base_dir, "01_raw"),
        "s1":  os.path.join(base_dir, "02_stage1"),
        "s2":  os.path.join(base_dir, "03_stage2"),
        "s3":  os.path.join(base_dir, "04_stage3")
    }
    for d in dirs.values(): 
        os.makedirs(d, exist_ok=True)

    # --- 3. 靜默下載 ---
    Observations.download_products(uncal_products, download_dir=dirs["raw"], flat=True)
    uncal_files = glob.glob(os.path.join(dirs["raw"], "*_uncal.fits"))

    if not uncal_files:
        return False

    # --- 4. 啟動照片進度條 (Stage 1 & 2) ---
    with tqdm(total=len(uncal_files), desc=f"⚙️ {tele_filter} 處理中", leave=False) as pbar:
        for f in uncal_files:
            filename = os.path.basename(f)
            rate_file_path = os.path.join(dirs["s1"], filename.replace("_uncal.fits", "_rate.fits"))
            
            # 更新進度條後面的狀態文字
            pbar.set_postfix(file=filename[-15:], step="Stage 1")
            
            pipe1 = Detector1Pipeline()
            pipe1.output_dir = dirs["s1"]
            pipe1.save_results = True
            pipe1.jump.maximum_cores = 'none' 
            pipe1.run(f)

            if instrument == "NIRCAM/IMAGE":
                pbar.set_postfix(file=filename[-15:], step="1/f 校正")
                destripe_1f_noise(rate_file_path)
            
            pbar.set_postfix(file=filename[-15:], step="Stage 2")
            pipe2 = Image2Pipeline()
            pipe2.output_dir = dirs["s2"]
            pipe2.save_results = True
            pipe2.run(rate_file_path)
            
            pbar.update(1) # 每處理完一張圖，進度條 +1

    # --- 5. Stage 3 疊合 ---
    asn_filename = "l3_asn.json"
    asn_path = os.path.join(dirs["s2"], asn_filename)
    cal_files = glob.glob(os.path.join(dirs["s2"], "*_cal.fits"))

    asn = asn_from_list(cal_files, product_name=f"{target}_{tele_filter}_final")
    with open(asn_path, 'w') as f:
        _, serialized = asn.dump()
        f.write(serialized)

    pipe3 = Image3Pipeline()
    pipe3.output_dir = dirs["s3"]
    pipe3.save_results = True
    pipe3.skymatch.skip = False              
    pipe3.skymatch.skymethod = 'match'       
    pipe3.skymatch.match_down = True         
    pipe3.skymatch.subtract = False          
    pipe3.source_catalog.skip = True
    pipe3.run(asn_path)

    return True # 成功處理完畢