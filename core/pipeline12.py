import os
import warnings
import numpy as np
from pathlib import Path
from tqdm import tqdm
from astropy.io import fits
from astropy.stats import SigmaClip, mad_std

from jwst.pipeline import Detector1Pipeline, Image2Pipeline
import logging

from photutils.background import Background2D, MedianBackground

# 關閉 JWST pipeline 囉嗦的日誌，保持畫面乾淨
logging.getLogger("stpipe").setLevel(logging.ERROR)

try: from config import ROOT_DIR
except ImportError:
    ROOT_DIR = Path("./")

def _destripe_nircam_1f(fits_path: Path):
    """
    💎 高階 1/f 除噪：利用 Background2D 避開大面積星系雲氣，防止過度扣除與暗帶產生。
    """
    with fits.open(fits_path, mode='update') as hdul:
        if hdul[0].header.get('DESTRIPE', False): return # type: ignore
            
        instrument = hdul[0].header.get('INSTRUME', '').strip().upper() # type: ignore
        if instrument != 'NIRCAM':
            hdul[0].header['DESTRIPE'] = (True, 'Skipped (Not NIRCam)') # type: ignore
            hdul.flush()
            return
            
        sci_data = hdul['SCI'].data # type: ignore
        
        # 1. 建立點光源遮罩 (把銳利的星星先遮起來)
        sigma_clip = SigmaClip(sigma=3.0)
        star_mask = sigma_clip(sci_data).mask # type: ignore

        # 2. 建立大尺度雲氣模型 (Background2D)
        # box_size=(128, 128) 代表我們只在乎大於這個尺寸的星系結構，忽略細細的 1/f 條紋
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bkg_estimator = MedianBackground()
            bkg = Background2D(
                sci_data, 
                box_size=(128, 128), 
                filter_size=(3, 3), 
                sigma_clip=sigma_clip,  # type: ignore
                bkg_estimator=bkg_estimator,
                mask=star_mask,
                fill_value=0.0 # 邊緣無法計算的地方補 0
            )

        # 3. 暫時將大尺度雲氣扣除，得到一張「平坦的殘差影像」
        # 這張圖裡面只剩下 1/f 條紋和高頻雜訊，雲氣已經不見了
        flat_residuals = sci_data - bkg.background

        # 4. NIRCam 切割與逐行掃描
        width = sci_data.shape[1]
        num_amps = 4
        amp_width = width // num_amps

        for amp in range(num_amps):
            start_col = amp * amp_width
            end_col = width if amp == num_amps - 1 else (amp + 1) * amp_width
            
            for row_idx in range(sci_data.shape[0]):
                # ⚠️ 注意：我們現在是拿「平坦影像」來計算 1/f 偏差
                segment_flat_data = flat_residuals[row_idx, start_col:end_col]
                segment_mask = star_mask[row_idx, start_col:end_col] # type: ignore
                
                valid_pixels = segment_flat_data[~segment_mask]
                
                if len(valid_pixels) > 50:
                    # 算出來的 offset 絕對純粹，不受星系干擾
                    offset = np.nanmedian(valid_pixels)
                    
                    # 5. 扣除！⚠️ 注意：我們是把 offset 從「原始影像 (sci_data)」扣掉！
                    sci_data[row_idx, start_col:end_col] -= offset

        hdul[0].header['DESTRIPE'] = (True, 'Advanced 2D-Bkg 1/f destriping applied') # type: ignore
        hdul.flush()

def run_stages_1_and_2(target: str, task: dict, uncal_files: list):
    """
    執行官方 Stage 1 & 2，並在中間安插 1/f 去雜訊處理。
    """
    filt = task.get("filter", "Unknown")
    
    base_dir = Path(ROOT_DIR) / target / filt
    s1_dir = base_dir / "02_stage1"
    s2_dir = base_dir / "03_stage2"
    
    s1_dir.mkdir(parents=True, exist_ok=True)
    s2_dir.mkdir(parents=True, exist_ok=True)

    print(f"  ⚙️ 啟動 Pipeline 1 & 2: 處理 {len(uncal_files)} 筆曝光...")

    with tqdm(total=len(uncal_files), desc=f"   [{filt}] 進度", leave=False) as pbar:
        for f_path in uncal_files:
            filename = Path(f_path).name
            rate_filename = filename.replace("_uncal.fits", "_rate.fits")
            cal_filename = filename.replace("_uncal.fits", "_cal.fits")
            
            rate_path = s1_dir / rate_filename
            cal_path = s2_dir / cal_filename
            
            # --- 【Checkpoint 檢查】如果 S2 已經完成，直接跳過 ---
            if cal_path.exists():
                pbar.set_postfix(file=filename[-15:], step="已完成 S2 (跳過)")
                pbar.update(1)
                continue
                
            # --- Stage 1: Detector Processing ---
            if not rate_path.exists():
                pbar.set_postfix(file=filename[-15:], step="Stage 1")
                pipe1 = Detector1Pipeline()
                pipe1.output_dir = str(s1_dir) # type: ignore
                pipe1.save_results = True
                pipe1.jump.maximum_cores = 'none' # 釋放多核心效能 # type: ignore
                pipe1.run(f_path)
            
            # --- 💉 攔截點：1/f 與放大器接縫處理 ---
            pbar.set_postfix(file=filename[-15:], step="1/f 去雜訊")
            _destripe_nircam_1f(rate_path)
            
            # --- Stage 2: Image Processing ---
            pbar.set_postfix(file=filename[-15:], step="Stage 2")
            pipe2 = Image2Pipeline()
            pipe2.output_dir = str(s2_dir) # type: ignore
            pipe2.save_results = True
            pipe2.run(str(rate_path)) # type: ignore
            
            pbar.update(1)