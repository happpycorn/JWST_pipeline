import os
import warnings
import numpy as np
from pathlib import Path
from tqdm import tqdm
from astropy.io import fits
from astropy.stats import SigmaClip, mad_std
from jwst import datamodels

from jwst.pipeline import Detector1Pipeline, Image2Pipeline
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed

from photutils.background import Background2D, MedianBackground

# 關閉 JWST pipeline 囉嗦的日誌，保持畫面乾淨
logging.getLogger("stpipe").setLevel(logging.ERROR)

try: from config import ROOT_DIR, PIPELINE_MAX_WORKERS, MAX_THREADS, DESTRIPE_EXCLUDE_PERCENTILES
except ImportError:
    ROOT_DIR = Path("./")
    PIPELINE_MAX_WORKERS = 3
    DESTRIPE_EXCLUDE_PERCENTILES = (10.0, 30.0, 50.0, 90.0)
    MAX_THREADS = "8"

def _destripe_single_amp_1f(fits_path: Path):
    """
    💎 單一放大器 1/f 除噪：處理已切分好的 512x2048 影像
    """
    with fits.open(fits_path, mode='update') as hdul:
        if hdul[0].header.get('DESTRIPE', False): return # type: ignore
            
        sci_data = hdul['SCI'].data # type: ignore
        
        # 1. 建立點光源遮罩
        sigma_clip = SigmaClip(sigma=3.0)
        star_mask = sigma_clip(sci_data).mask # type: ignore

        # 2. 建立大尺度雲氣模型 (注意：此時寬度只剩 512，box_size 依然可以用 128)
        #
        # exclude_percentile 由嚴到寬逐級嘗試：擁擠視野 (球狀星團、銀河核球)
        # 的星點遮罩比例高，用預設的 10 會讓每一個方格都不合格、直接丟例外。
        # 詳見 config.DESTRIPE_EXCLUDE_PERCENTILES 的說明。
        background, used_ep = None, None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bkg_estimator = MedianBackground()
            for ep in DESTRIPE_EXCLUDE_PERCENTILES:
                try:
                    bkg = Background2D(
                        sci_data,
                        box_size=(128, 128),
                        filter_size=(3, 3),
                        sigma_clip=sigma_clip,  # type: ignore
                        bkg_estimator=bkg_estimator,
                        mask=star_mask,
                        fill_value=0.0,
                        exclude_percentile=ep,
                    )
                    background, used_ep = bkg.background, ep
                    break
                except Exception:
                    continue

        if background is None:
            # 連最寬鬆的門檻都建不出二維背景，退回全域中位數。這比讓整個檔案
            # 失敗好：1/f 條紋的逐行修正才是這一步的主要目的，大尺度背景模型
            # 只是為了讓逐行中位數不被雲氣梯度帶偏。
            background = np.nanmedian(sci_data[~star_mask]) if (~star_mask).any() else 0.0
            used_ep = -1

        # 3. 得到平坦殘差
        flat_residuals = sci_data - background

        # 4. 逐行掃描 (不需要再分 4 個 amp 了)
        for row_idx in range(sci_data.shape[0]):
            row_flat = flat_residuals[row_idx, :]
            row_mask = star_mask[row_idx, :] # type: ignore
            
            valid_pixels = row_flat[~row_mask]
            
            if len(valid_pixels) > 20: # 稍微降低門檻，因為寬度只剩 512
                offset = np.nanmedian(valid_pixels)
                sci_data[row_idx, :] -= offset

        hdul[0].header['DESTRIPE'] = (True, 'Advanced 1/f destriping applied (Single Amp)') # type: ignore
        hdul[0].header['DSTRPEP'] = (used_ep, 'Background2D exclude_percentile used (-1=flat)') # type: ignore
        hdul.flush()

def _split_rate_into_amps(rate_path: Path) -> list[Path]:
    """
    🔪 將 Stage 1 產出的 _rate.fits 切分成 4 個獨立的 Amplifier 檔案，
    並修改 Subarray Metadata 欺騙 Stage 2 管線。
    """
    with datamodels.open(str(rate_path)) as model:
        instrument = model.meta.instrument.name.upper()
        
        # 如果不是 NIRCam，不切塊，直接除噪後回傳原檔案列表
        if instrument != 'NIRCAM':
            _destripe_single_amp_1f(rate_path)
            return [rate_path]
            
        width = model.data.shape[1]
        num_amps = 4
        amp_width = width // num_amps
        
        split_paths = []
        for i in range(num_amps):
            start = i * amp_width
            end = (i + 1) * amp_width
            
            # 複製獨立的 Model 容器
            slice_model = model.copy()
            
            # 實體切割所有關鍵陣列
            slice_model.data = model.data[:, start:end]
            slice_model.err = model.err[:, start:end]
            slice_model.dq = model.dq[:, start:end]
            
            # 如果有變異數陣列，也必須一起切
            if hasattr(slice_model, 'var_poisson') and slice_model.var_poisson is not None:
                slice_model.var_poisson = slice_model.var_poisson[:, start:end]
            if hasattr(slice_model, 'var_rnoise') and slice_model.var_rnoise is not None:
                slice_model.var_rnoise = slice_model.var_rnoise[:, start:end]
            
            # 🌟 核心關鍵：修改 Subarray 位置，JWST 座標是 1-indexed
            original_xstart = model.meta.subarray.xstart if model.meta.subarray.xstart is not None else 1
            slice_model.meta.subarray.xstart = original_xstart + start
            slice_model.meta.subarray.xsize = amp_width
            
            # 儲存切片檔案
            new_name = rate_path.name.replace("_rate.fits", f"_amp{i}_rate.fits")
            new_path = rate_path.parent / new_name
            slice_model.save(str(new_path))
            
            # 🌟 獨立執行 1/f 除噪
            _destripe_single_amp_1f(new_path)
            
            split_paths.append(new_path)
            
    return split_paths

def _init_worker():
    """
    💎 平行 worker 初始化：把 OMP/OpenBLAS 執行緒數平分給每個 worker process，
    避免 N 個 worker 各自搶 config.py 設定的 8 個執行緒，造成 CPU 過度訂閱
    (oversubscription)。必須在任何 numpy/scipy/BLAS 運算之前設定才會生效，
    所以放在 ProcessPoolExecutor 的 initializer，保證每個子行程一啟動就套用。
    """
    try:
        total_threads = int(MAX_THREADS)
    except (TypeError, ValueError):
        total_threads = 8
    per_worker = max(1, total_threads // max(1, int(PIPELINE_MAX_WORKERS)))
    os.environ["OMP_NUM_THREADS"] = str(per_worker)
    os.environ["OPENBLAS_NUM_THREADS"] = str(per_worker)
    logging.getLogger("stpipe").setLevel(logging.ERROR)


def _process_single_exposure(f_path: str, s1_dir: str, s2_dir: str) -> str:
    """
    🧵 平行處理單位：完整跑完單一曝光檔案的 Stage 1 -> 切塊/1f 除噪 -> Stage 2。
    每個檔案彼此獨立、互不依賴，天然適合丟進 ProcessPoolExecutor 跨檔案平行化。
    """
    s1_dir = Path(s1_dir)
    s2_dir = Path(s2_dir)
    filename = Path(f_path).name
    rate_filename = filename.replace("_uncal.fits", "_rate.fits")
    rate_path = s1_dir / rate_filename

    # --- 檢查 S2 是否全部跑完 (包含 amp0~amp3) ---
    # 簡單檢查第一塊 amp0 的 cal 是否存在即可
    test_cal_name = rate_filename.replace("_rate.fits", "_amp0_cal.fits")
    if (s2_dir / test_cal_name).exists():
        return f"⏭️ {filename} 已完成 S2，跳過"

    # --- Stage 1: Detector Processing ---
    if not rate_path.exists():
        pipe1 = Detector1Pipeline()
        pipe1.output_dir = str(s1_dir) # type: ignore
        pipe1.save_results = True
        pipe1.jump.maximum_cores = 'none' # type: ignore
        pipe1.run(f_path)

    # --- 🔪 攔截點：實體切塊與各自 1/f 除噪 ---
    amp_rate_paths = _split_rate_into_amps(rate_path)

    # --- Stage 2: 獨立送入 Image Processing ---
    for amp_rate in amp_rate_paths:
        pipe2 = Image2Pipeline()
        pipe2.output_dir = str(s2_dir) # type: ignore
        pipe2.save_results = True
        pipe2.run(str(amp_rate)) # type: ignore

    return f"✅ {filename} 完成"


def run_stages_1_and_2(target: str, task: dict, uncal_files: list):
    filt = task.get("filter", "Unknown")

    base_dir = Path(ROOT_DIR) / target / filt
    s1_dir = base_dir / "02_stage1"
    s2_dir = base_dir / "03_stage2"

    s1_dir.mkdir(parents=True, exist_ok=True)
    s2_dir.mkdir(parents=True, exist_ok=True)

    n_workers = max(1, int(PIPELINE_MAX_WORKERS))
    print(f"  ⚙️ 啟動 Pipeline 1 & 2: 處理 {len(uncal_files)} 筆曝光 (平行 {n_workers} workers)...")

    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as executor:
        futures = {
            executor.submit(_process_single_exposure, f_path, str(s1_dir), str(s2_dir)): f_path
            for f_path in uncal_files
        }
        n_ok, failures = 0, []
        with tqdm(total=len(uncal_files), desc=f"   [{filt}] 進度", leave=False) as pbar:
            for future in as_completed(futures):
                f_path = futures[future]
                try:
                    result = future.result()
                    n_ok += 1
                    pbar.set_postfix(file=Path(f_path).name[-15:])
                except Exception as e:
                    failures.append((Path(f_path).name, str(e)))
                    print(f"    ❌ {Path(f_path).name} 處理失敗: {e}")
                pbar.update(1)

    # 一定要彙總：先前每個檔案失敗只印一行、沒有任何統計，結果 100% 失敗時
    # 這個函式仍然正常返回，呼叫端照樣印「✅ 波段完成」，直到 Stage 3 找不到
    # 任何 cal 檔才發現不對。
    print(f"    📊 Stage 1&2 統計：成功 {n_ok} / 失敗 {len(failures)}"
          f" (共 {len(uncal_files)})")
    if failures:
        from collections import Counter
        for msg, cnt in Counter(m.split("(")[0][:110] for _, m in failures).most_common(3):
            print(f"       ×{cnt}  {msg}")
    return n_ok, len(failures)