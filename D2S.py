import os
import glob
import subprocess
import numpy as np
from astropy.io import fits
from astropy.stats import mad_std
from astroquery.mast import Observations
from jwst.pipeline import Detector1Pipeline, Image2Pipeline, Image3Pipeline

# 🚀 效能優化 1：強制底層數學運算庫使用多執行緒 (請放在 import numpy 之後的最前面)
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"

def destripe_1f_noise(fits_path):
    with fits.open(fits_path, mode='update') as hdul:
        instrument = hdul[0].header.get('INSTRUME', '').strip().upper()
        sci_data = hdul['SCI'].data
        
        # 🛡️ 防護 1：使用強健統計學 (MAD) 來避開大星雲的干擾
        global_med = np.nanmedian(sci_data)
        global_mad = mad_std(sci_data, ignore_nan=True)
        
        # 🛡️ 防護 2：極度嚴格的遮罩。只要大於背景 0.5 倍 MAD，就當作星雲保護起來
        threshold = global_med + 0.5 * global_mad
        bg_mask = sci_data < threshold

        width = sci_data.shape[1]
        num_amps = 4
        amp_width = width // num_amps

        print(f"🧹 [{instrument}] 啟動 4 區塊去條紋 (星雲保護機制 ON)...")

        for amp in range(num_amps):
            start_col = amp * amp_width
            end_col = width if amp == num_amps - 1 else (amp + 1) * amp_width
            
            for row_idx in range(sci_data.shape[0]):
                segment_data = sci_data[row_idx, start_col:end_col]
                segment_mask = bg_mask[row_idx, start_col:end_col]
                
                # 至少要有 30 個純粹的黑背景像素，這行才具備計算雜訊的資格
                if np.sum(segment_mask) > 30: 
                    # 算出這一段的背景中位數
                    bg_median = np.nanmedian(segment_data[segment_mask])
                    
                    # 🌟 關鍵修正：計算「純 1/f 波動偏移量」，而不是整個背景值
                    offset = bg_median - global_med
                    
                    # 🛡️ 防護 3：終極安全鎖。
                    # 1/f 雜訊通常很小。如果偏差超過了 2 倍 MAD，代表遮罩破功、算到星雲了。
                    # 這時我們「放棄扣除」這一行，保全星雲！
                    if abs(offset) < (2 * global_mad):
                        sci_data[row_idx, start_col:end_col] -= offset

        hdul.flush()
        
    print("✨ 1/f 校正完成！雜訊已抹平，且星雲毫髮無傷。")
    return fits_path

def d2s_pipeline(target, instrument, tele_filter):
    print(f"\n{'='*50}")
    print(f"🚀 啟動優化版管線: {target} | {instrument} | {tele_filter}")
    print(f"{'='*50}")
    
    base_dir = f"/mnt/c/Users/happp/Documents/JWST/{target}/{tele_filter}"

    dirs = {
        "raw": os.path.join(base_dir, "01_raw"),
        "s1": os.path.join(base_dir, "02_stage1"),
        "s2": os.path.join(base_dir, "03_stage2"),
        "s3": os.path.join(base_dir, "04_stage3")
    }
    for d in dirs.values(): os.makedirs(d, exist_ok=True)

    print("▶ 正在聯繫 MAST 資料庫...")
    obs_table = Observations.query_criteria(target_name=target, obs_collection="JWST")
    mask = (obs_table['instrument_name'] == instrument) & (obs_table['filters'] == tele_filter)
    filtered_obs = obs_table[mask]

    if len(filtered_obs) > 0:
        products = Observations.get_product_list(filtered_obs)
        uncal_products = Observations.filter_products(products, productSubGroupDescription="UNCAL", extension="fits")
        print(f"📥 下載/確認 {len(uncal_products)} 個原始檔...")
        Observations.download_products(uncal_products, download_dir=dirs["raw"], flat=True)
    else: 
        print(f"❌ 找不到資料，跳過。")
        return

    uncal_files = glob.glob(os.path.join(dirs["raw"], "*_uncal.fits"))
    for f in uncal_files:
        filename = os.path.basename(f)
        print(f"\n⚙️ 正在處理: {filename}")
        
        # 🚀 效能優化 2：解鎖 Stage 1 管線的多核心運算
        print("  - 執行 Stage 1 (開啟 Jump 多核心加速)...")
        pipe1 = Detector1Pipeline()
        pipe1.output_dir = dirs["s1"]
        pipe1.save_results = True
        # 設定使用一半的核心數 (對於 16 執行緒的 CPU 來說會使用 8 個)
        # 如果你發現記憶體爆掉，請改成 'quarter' 或 'none'
        # pipe1.jump.maximum_cores = 'half' 
        pipe1.run(f)

        rate_file_path = os.path.join(dirs["s1"], filename.replace("_uncal.fits", "_rate.fits"))
        
        # 自訂演算法
        destripe_1f_noise(rate_file_path)
        
        # 🚀 執行 Stage 2 (Stage 2 大部分步驟不支援多核心，所以照常執行)
        print("  - 執行 Stage 2...")
        pipe2 = Image2Pipeline()
        pipe2.output_dir = dirs["s2"]
        pipe2.save_results = True
        pipe2.run(rate_file_path)

    print("\n📝 正在生成 Stage 3 點名單 (ASN)...")
    os.chdir(dirs["s2"])
    asn_file = "l3_asn.json"
    product_name = f"{target}_{tele_filter}_final"
    cal_files = glob.glob("*_cal.fits")
    subprocess.run(["asn_from_list", "-o", asn_file, "--product-name", product_name] + cal_files)

    print("🌟 啟動 Stage 3 終極疊合...")
    pipe3 = Image3Pipeline()
    pipe3.output_dir = dirs["s3"]
    pipe3.save_results = True
    pipe3.run(os.path.join(dirs["s2"], asn_file))