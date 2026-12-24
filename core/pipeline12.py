import os
import warnings
import numpy as np
from pathlib import Path
from tqdm import tqdm
from astropy.io import fits
from astropy.stats import SigmaClip, mad_std
from scipy.stats import norm
from scipy.ndimage import median_filter
from jwst import datamodels

from jwst.pipeline import Detector1Pipeline, Image2Pipeline
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed

from photutils.background import Background2D, MedianBackground

# 關閉 JWST pipeline 囉嗦的日誌，保持畫面乾淨
logging.getLogger("stpipe").setLevel(logging.ERROR)

try: from config import ROOT_DIR, PIPELINE_MAX_WORKERS, MAX_THREADS, DESTRIPE_EXCLUDE_PERCENTILES, MIN_VALID_BOX_FRAC, DESTRIPE_STRIPE_THRESHOLD, DESTRIPE_ROW_PERCENTILE, DESTRIPE_CONTAM_THRESHOLD, DESTRIPE_HIGHPASS_ROWS, REFPIX_ALGORITHM, DESTRIPE_STAGE1_ENABLED
except ImportError:
    ROOT_DIR = Path("./")
    PIPELINE_MAX_WORKERS = 3
    DESTRIPE_EXCLUDE_PERCENTILES = (10.0, 30.0, 50.0, 90.0)
    MIN_VALID_BOX_FRAC = 0.3
    DESTRIPE_STRIPE_THRESHOLD = 0.070
    DESTRIPE_ROW_PERCENTILE = 20.0
    DESTRIPE_CONTAM_THRESHOLD = 0.05
    DESTRIPE_HIGHPASS_ROWS = 7
    REFPIX_ALGORITHM = "sirs"
    DESTRIPE_STAGE1_ENABLED = False
    MAX_THREADS = "8"

def _measure_row_striping(sci_data, star_mask):
    """
    量殘留的逐列條紋強度，回傳【無量綱】比值：
    逐列中位數的相鄰差 MAD ÷ 純雜訊下該有的相鄰差。

    ⚠️ 一定要正規化，不能用原始的 MAD 當門檻。每個列中位數本身就帶著
    σ/√n 的統計雜訊，所以原始 MAD 的大小會跟著資料的雜訊水準跑 —— 深曝光
    跟淺曝光、不同儀器之間根本不能比。實測 NGC 5134 (0.2 ks 快照) 的原始
    MAD 落在 0.047~0.076，而 Terzan 5 (15.6 ks) 是 0.013~0.367，同一個
    絕對門檻在兩邊的意義完全不同：0.070 在 Terzan 5 剛好切在雙峰的谷底，
    在 NGC 5134 卻切進分佈內部、只挑掉最上面 17%，導致大量真的有條紋的
    切片被跳過 (使用者一眼就看出成品條紋沒處理掉)。

    正規化之後比值有明確意義：1.0 代表逐列抖動跟純雜訊一樣、沒有真的條紋；
    數值越大代表條紋結構越強。分母的 1.253 是中位數標準誤相對標準差的係數，
    √2 是因為取了相鄰差。
    """
    ny = sci_data.shape[0]
    row_med = np.full(ny, np.nan)
    row_npix = np.full(ny, np.nan)
    for r in range(ny):
        v = sci_data[r][~star_mask[r]]
        v = v[np.isfinite(v)]
        if v.size >= 20:
            row_med[r] = np.median(v)
            row_npix[r] = v.size
    ok = np.isfinite(row_med)
    if ok.sum() <= 10:
        return None

    raw = float(mad_std(np.diff(row_med[ok])))
    sky = sci_data[np.isfinite(sci_data) & ~star_mask]
    if sky.size < 100:
        return None
    sigma = float(mad_std(sky))
    n_per_row = float(np.nanmedian(row_npix))
    if not np.isfinite(sigma) or sigma <= 0 or not np.isfinite(n_per_row) or n_per_row <= 0:
        return None
    noise_floor = 1.253 * sigma / np.sqrt(n_per_row) * np.sqrt(2)
    if noise_floor <= 0:
        return None
    return raw / noise_floor


def _destripe_single_amp_1f(fits_path: Path):
    """
    💎 單一放大器 1/f 除噪：處理已切分好的 512x2048 影像

    ⚠️ 這一步是「疊在官方 refpix 之上」的額外修正，不是唯一的 1/f 處理。
    Detector1Pipeline 的 refpix 已經用參考像素做過修正了，所以這裡先量殘留
    條紋、夠低就整段跳過 —— 對已經乾淨的切片再修一次只會製造過扣。
    詳見 config.DESTRIPE_STRIPE_THRESHOLD。
    """
    with fits.open(fits_path, mode='update') as hdul:
        if hdul[0].header.get('DESTRIPE', False): return # type: ignore

        sci_data = hdul['SCI'].data # type: ignore

        # 1. 建立點光源遮罩
        sigma_clip = SigmaClip(sigma=3.0)
        star_mask = sigma_clip(sci_data).mask # type: ignore

        # 1.5 先看 refpix 之後還剩多少條紋，夠乾淨就別再動它
        stripe = _measure_row_striping(sci_data, star_mask)
        if stripe is not None and stripe < DESTRIPE_STRIPE_THRESHOLD:
            hdul[0].header['DESTRIPE'] = (False, 'skipped: refpix residual already low') # type: ignore
            hdul[0].header['DSTRPMET'] = (stripe, 'residual row-striping metric (MAD)') # type: ignore
            hdul[0].header['DSTRPEP'] = (-2, 'no Background2D fit needed (skipped)') # type: ignore
            hdul.flush()
            return

        # 2. 建立大尺度雲氣模型 (注意：此時寬度只剩 512，box_size 依然可以用 128)
        #
        # exclude_percentile 由嚴到寬逐級嘗試：擁擠視野 (球狀星團、銀河核球)
        # 的星點遮罩比例高，用預設的 10 會讓每一個方格都不合格、直接丟例外。
        # 詳見 config.DESTRIPE_EXCLUDE_PERCENTILES 的說明。
        box_size = (128, 128)
        box_total_px = box_size[0] * box_size[1]
        background, used_ep = None, None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bkg_estimator = MedianBackground()
            for ep in DESTRIPE_EXCLUDE_PERCENTILES:
                try:
                    bkg = Background2D(
                        sci_data,
                        box_size=box_size,
                        filter_size=(3, 3),
                        sigma_clip=sigma_clip,  # type: ignore
                        bkg_estimator=bkg_estimator,
                        mask=star_mask,
                        fill_value=0.0,
                        exclude_percentile=ep,
                    )
                    # 🌟 沒拋例外不代表擬合是對的：exclude_percentile 太嚴時可能
                    # 只有兩三個方格真正合格，其餘全靠這兩三格內插出一張假的
                    # 平坦背景 (見 config.MIN_VALID_BOX_FRAC 的說明)。這裡直接
                    # 檢查有多少方格是「真正算出來的」而不是內插補的，太少就
                    # 當作這一級失敗，往下一級 exclude_percentile 升級。
                    min_required_px = box_total_px * (1 - ep / 100.0)
                    valid_frac = float(np.mean(bkg.npixels_mesh >= min_required_px))
                    if valid_frac < MIN_VALID_BOX_FRAC:
                        continue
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
        #
        # 先把每一列的三個統計量一次算完，再決定要用哪個估計量 —— 因為「該用
        # 中位數還是低百分位」取決於這張切片的汙染程度，得先量過才知道。
        z_low = float(-norm.ppf(DESTRIPE_ROW_PERCENTILE / 100.0))
        n_rows = sci_data.shape[0]
        row_med = np.full(n_rows, np.nan)
        row_low = np.full(n_rows, np.nan)
        row_sig = np.full(n_rows, np.nan)
        for row_idx in range(n_rows):
            valid_pixels = flat_residuals[row_idx][~star_mask[row_idx]]
            valid_pixels = valid_pixels[np.isfinite(valid_pixels)]
            if valid_pixels.size > 20:  # 稍微降低門檻，因為寬度只剩 512
                row_med[row_idx] = np.median(valid_pixels)
                row_low[row_idx] = np.percentile(valid_pixels, DESTRIPE_ROW_PERCENTILE)
                row_sig[row_idx] = mad_std(valid_pixels)

        # 汙染指標：(中位數 − 偏差校正後的低百分位) / σ。
        # 常態分佈下低百分位落在 −z·σ，把 z·σ 加回去就得到一個「應該等於中位數」
        # 的估計量。兩者的差值因此直接量到「中位數被單邊汙染往上推了多少」。
        ok = np.isfinite(row_med) & np.isfinite(row_sig) & (row_sig > 0)
        contam = float(np.median(
            (row_med[ok] - (row_low[ok] + z_low * row_sig[ok])) / row_sig[ok]
        )) if ok.sum() > 10 else 0.0

        # 汙染小就用中位數，汙染大才換低百分位。
        #
        # 為什麼不固定用低百分位：它的低估量正比於該列的 σ，而 σ 在延展發射
        # 填滿視野時會隨位置大幅變化 (NGC 5134 實測單一切片內 σ 從 0.14 到
        # 0.645)，於是憑空生出一道跟星系形狀相關的梯度。Stage 3 每張圖只解一個
        # 純量 offset，修不掉切片內部的梯度，拼接處就露出階梯。
        # 詳見 config.DESTRIPE_CONTAM_THRESHOLD。
        use_low = contam > DESTRIPE_CONTAM_THRESHOLD
        row_offset = row_low if use_low else row_med

        # 沿 y 高通：把「星系那種平滑變化」濾掉，只留「1/f 那種列間跳動」。
        #
        # 逐列統計沒辦法分辨「這一列比較亮是因為 1/f offset」還是「因為星系在
        # 這裡比較亮」—— SigmaClip 遮的是離群值，遮不到平滑的延展天體，於是
        # 星系被一列一列扣掉 (NGC 5134 實測 offset 與該列亮度相關 +0.72)，每個
        # amp 切片扣掉的量不同，拼起來就是背景上的矩形階梯。
        # 兩者在 y 方向的頻率不同：1/f 列與列之間不相關，星系高度相關。對逐列
        # offset 序列做高通就能分離。實測相關從 0.72 降到 0.30，而列間跳動
        # (真正的 1/f 訊號) 保留 98%。
        # 詳見 config.DESTRIPE_HIGHPASS_ROWS。
        if DESTRIPE_HIGHPASS_ROWS and DESTRIPE_HIGHPASS_ROWS > 1:
            valid = np.isfinite(row_offset)
            if valid.sum() > 10:
                idx = np.arange(n_rows)
                filled = np.interp(idx, idx[valid], row_offset[valid])
                smooth = median_filter(filled, size=int(DESTRIPE_HIGHPASS_ROWS), mode='nearest')
                row_offset = np.where(valid, filled - smooth, np.nan)

        for row_idx in range(n_rows):
            if np.isfinite(row_offset[row_idx]):
                sci_data[row_idx, :] -= row_offset[row_idx]

        hdul[0].header['DESTRIPE'] = (True, 'Advanced 1/f destriping applied (Single Amp)') # type: ignore
        hdul[0].header['DSTRPMET'] = (stripe if stripe is not None else -1.0,
                                      'residual row-striping metric (normalised)') # type: ignore
        hdul[0].header['DSTRPCON'] = (contam, 'contamination indicator (med-corrected pctile)/sigma') # type: ignore
        hdul[0].header['DSTRPEST'] = ('pct%g' % DESTRIPE_ROW_PERCENTILE if use_low else 'median',
                                      'row offset estimator chosen') # type: ignore
        hdul[0].header['DSTRPHP'] = (DESTRIPE_HIGHPASS_ROWS, 'row-direction high-pass window (0=off)') # type: ignore
        hdul[0].header['DSTRPEP'] = (used_ep, 'Background2D exclude_percentile used (-1=flat)') # type: ignore
        hdul.flush()

def _split_rate_into_amps(rate_path: Path) -> list[Path]:
    """
    🔪 將 Stage 1 產出的 _rate.fits 切分成 4 個獨立的 Amplifier 檔案，
    並修改 Subarray Metadata 欺騙 Stage 2 管線。
    """
    with datamodels.open(str(rate_path)) as model:
        instrument = model.meta.instrument.name.upper()
        
        # 未切塊的影像也必須遵守開關，避免在整個 MIRI 星系場逐列扣掉天體。
        if instrument != 'NIRCAM':
            if DESTRIPE_STAGE1_ENABLED:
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
            
            # 🌟 舊的 Stage-1 逐列 1/f 除噪 (image1overf 手工版，對延展發射會過扣)。
            # 標準流程已改由 Stage 3.5 self-blur 取代，預設關閉。詳見
            # config.DESTRIPE_STAGE1_ENABLED 與 NOTES.md。
            if DESTRIPE_STAGE1_ENABLED:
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
        # refpix 用 SIRS 而非預設 median：只碰參考像素、不吃星雲，在源頭多扣
        # ~26% 的殘留 1/f。詳見 config.REFPIX_ALGORITHM 與 NOTES.md。
        pipe1.refpix.refpix_algorithm = REFPIX_ALGORITHM # type: ignore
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

    # ⚠️ 曾經在這裡加過 max_tasks_per_child=8，想解決 worker 長壽命導致記憶體
    # 越漲越高、逼機器狂換 swap 的問題。實測結果是它會導致死鎖——三個 worker
    # 幾乎同時處理完各自的 8 個任務、同時觸發回收時，process pool 卡死不動
    # (兩次重跑都精準卡在 24 = 3×8 這個任務數，process 存活但幾乎不吃 CPU，
    # 掛了將近 10 小時)。懷疑是 CRDS 或 _init_worker 設的執行緒環境變數在
    # worker 重生時沒有乾淨地重新初始化。移除，寧可接受原本的記憶體風險
    # (配合 config.CROP_DEC_RANGE 已經先把檔案數砍掉快 30%，加上人工盯著)，
    # 也不要在不知情的情況下卡死。要重新處理這個問題，得用手動分批重建
    # ProcessPoolExecutor 的方式，不要再用這個 stdlib 參數。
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
