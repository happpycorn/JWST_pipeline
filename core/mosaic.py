import os
import glob
import time
import warnings
import numpy as np
from pathlib import Path
from contextlib import contextmanager
from tqdm import tqdm
from astropy.io import fits
from astropy.stats import sigma_clip, mad_std

from jwst.associations.asn_from_list import asn_from_list
from jwst.pipeline import Image3Pipeline
from scipy.ndimage import distance_transform_edt
from jwst import datamodels

from reproject import reproject_interp
from reproject.mosaicking import find_optimal_celestial_wcs

import logging

from core.graph_bg_matcher import equalize_backgrounds
logging.getLogger("stpipe").setLevel(logging.ERROR)

try:
    from config import ROOT_DIR, TWEAKREG_ABS_REFCAT, TWEAKREG_SNR_THRESHOLD, TWEAKREG_MINOBJ, TWEAKREG_SEARCHRAD, CHUNK_SIZE_LIMIT_MB
except ImportError:
    ROOT_DIR = Path("./")
    TWEAKREG_ABS_REFCAT = 'GAIADR3'
    TWEAKREG_SNR_THRESHOLD = 5.0
    TWEAKREG_MINOBJ = 5
    TWEAKREG_SEARCHRAD = 5.0
    CHUNK_SIZE_LIMIT_MB = 4096

@contextmanager
def _timed(label: str, timings: dict, quiet: bool = False):
    """💎 輕量計時工具：把耗時累計進 timings dict，用來診斷 Stage 3 瓶頸在哪。"""
    t0 = time.perf_counter()
    yield
    dt = time.perf_counter() - t0
    timings[label] = timings.get(label, 0.0) + dt
    if not quiet:
        print(f"    ⏱️  [{label}] 耗時 {dt:.1f} 秒")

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

def _custom_median_coadd(tweakreg_files: list, output_path: str, s3_dir: Path, timings: dict = None):
    """
    💎 終極疊合引擎：圖論亮度統一 + 距離羽化權重 + 分塊 Sigma-Clip 疊合
    """
    if timings is None:
        timings = {}

    if not tweakreg_files:
        print("    ❌ 找不到 _tweakreg.fits 檔案，疊合中止。")
        return

    print(f"    🗺️ 正在計算 {len(tweakreg_files)} 張影像的最佳 Master WCS 畫布...")

    # 1. 圖論背景拉平
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with _timed("背景拉平 (equalize_backgrounds)", timings):
            input_data = equalize_backgrounds(tweakreg_files)
        with _timed("最佳 WCS 計算 (find_optimal_celestial_wcs)", timings):
            wcs_out, shape_out = find_optimal_celestial_wcs(input_data)

    print(f"    📏 畫布尺寸: {shape_out[1]} x {shape_out[0]} 像素")
    print("    ✨ 執行無損投影與羽化權重計算...")

    n_images = len(input_data)
    ny, nx = shape_out

    # 🌟 記憶體防護：兩份 (data + weight) 全畫布立方體預估大小，超過
    # CHUNK_SIZE_LIMIT_MB 就改用磁碟 memmap 暫存，避免像現在這樣把
    # n_images 張全畫布陣列整個攤在實體 RAM 裡 (張數一多，很容易直接把
    # 記憶體榨乾、逼系統開始 swap，反而更慢甚至被 OOM Killer 幹掉)。
    est_cube_mb = (n_images * ny * nx * 4 * 2) / (1024 ** 2)
    use_memmap = est_cube_mb > CHUNK_SIZE_LIMIT_MB
    tmp_dir = None

    if use_memmap:
        tmp_dir = Path(s3_dir) / "_coadd_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        print(f"    💾 預估疊合暫存需要 {est_cube_mb:.0f} MB，超過上限 {CHUNK_SIZE_LIMIT_MB} MB，"
              f"改用磁碟 memmap 暫存陣列 ({tmp_dir})。")
        stacked_data = np.memmap(tmp_dir / "data_cube.dat", dtype=np.float32, mode='w+', shape=(n_images, ny, nx))
        stacked_weight = np.memmap(tmp_dir / "weight_cube.dat", dtype=np.float32, mode='w+', shape=(n_images, ny, nx))
    else:
        stacked_data = np.empty((n_images, ny, nx), dtype=np.float32)
        stacked_weight = np.empty((n_images, ny, nx), dtype=np.float32)

    # 🌟 設定邊緣羽化的漸層寬度 (單位: 像素)
    FEATHER_PIXELS = 15.0

    # 2. 雙重投影：Data 與 Weight，直接寫進預先配置好的立方體 (不再用 list
    # 蒐集完再 np.array() 轉換 —— 那個轉換本身會再複製一份全畫布資料，
    # 等於平白讓峰值記憶體再多一倍)。逐張累計計時，避免洗版，最後印一次平均。
    reproject_total_time = 0.0
    for i, (data, wcs_slice) in enumerate(tqdm(input_data, desc="    [投影與羽化]", leave=False)):
        img_t0 = time.perf_counter()

        # 計算有效像素的邊緣距離
        valid_mask = ~np.isnan(data) & (data != 0)
        dist_map = distance_transform_edt(valid_mask)

        # 轉換為 0.0 ~ 1.0 的漸層權重圖
        weight_map = np.clip(dist_map / FEATHER_PIXELS, 0.0, 1.0) # type: ignore

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # 同步投影
            proj_data, _ = reproject_interp((data, wcs_slice), wcs_out, shape_out=shape_out)
            proj_weight, _ = reproject_interp((weight_map, wcs_slice), wcs_out, shape_out=shape_out)

        stacked_data[i] = proj_data
        stacked_weight[i] = proj_weight

        reproject_total_time += time.perf_counter() - img_t0

    timings["投影與羽化 (reproject_interp)"] = timings.get("投影與羽化 (reproject_interp)", 0.0) + reproject_total_time
    avg_per_image = reproject_total_time / n_images if n_images else 0.0
    print(f"    ⏱️  [投影與羽化] 耗時 {reproject_total_time:.1f} 秒 (共 {n_images} 張，平均 {avg_per_image:.2f} 秒/張)")

    print("    ✨ 執行加權 Kappa-Sigma 疊合...")

    array_final = np.full((ny, nx), np.nan, dtype=np.float32)
    footprint_final = np.zeros((ny, nx), dtype=bool)

    # 🌟 3. 分塊處理 (Chunking) 以顯示進度條並節省記憶體
    chunk_size = 100  # 每次處理 100 行
    n_chunks = 0
    stacking_total_time = 0.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)

        for y_start in tqdm(range(0, ny, chunk_size), desc="    [疊圖進度]"):
            chunk_t0 = time.perf_counter()
            y_end = min(y_start + chunk_size, ny)

            # 擷取目前的 Chunk (形狀: 96, chunk_size, nx)
            data_chunk = stacked_data[:, y_start:y_end, :]
            weight_chunk = stacked_weight[:, y_start:y_end, :]

            # 沿 Z 軸尋找並剔除極端值
            clipped_data = sigma_clip(
                data_chunk, sigma=3.0, maxiters=3, axis=0, masked=True, stdfunc=mad_std,
            )

            if isinstance(clipped_data, tuple):
                clipped_data = clipped_data[0]

            # 建立有效像素遮罩 (未被剔除 且 不是 NaN 的像素)
            valid_mask = ~clipped_data.mask & ~np.isnan(data_chunk) # type: ignore

            # 🌟 4. 加權平均 (Weighted Average)
            weighted_sum = np.nansum(data_chunk * weight_chunk * valid_mask, axis=0)
            sum_of_weights = np.nansum(weight_chunk * valid_mask, axis=0)

            # 避免除以 0 的錯誤
            valid_pixels = sum_of_weights > 0

            chunk_result = np.full((y_end - y_start, nx), np.nan)
            chunk_result[valid_pixels] = weighted_sum[valid_pixels] / sum_of_weights[valid_pixels]

            # 填入最終畫布
            array_final[y_start:y_end, :] = chunk_result

            # 這個 chunk 裡「至少有一張輸入圖覆蓋到」的像素，逐 chunk 累積，
            # 取代原本疊完才對整個 stacked_data 重算一次 footprint 的做法
            # (那樣等於又把整份立方體讀過一遍，memmap 版本下尤其浪費 I/O)。
            footprint_final[y_start:y_end, :] = np.any(~np.isnan(data_chunk), axis=0)

            n_chunks += 1
            stacking_total_time += time.perf_counter() - chunk_t0

    timings["Sigma-Clip 疊合"] = timings.get("Sigma-Clip 疊合", 0.0) + stacking_total_time
    print(f"    ⏱️  [Sigma-Clip 疊合] 耗時 {stacking_total_time:.1f} 秒 (共 {n_chunks} 個 chunks)")

    array_final[~footprint_final] = np.nan

    # 5. 儲存結果
    header_out = wcs_out.to_header()
    fits.writeto(output_path, array_final, header_out, overwrite=True)
    print(f"    💾 高品質加權疊合影像已儲存至: {Path(output_path).name}")

    # 清掉 memmap 暫存檔 (資料已經寫進最終的 output_path 了)
    if use_memmap:
        del stacked_data, stacked_weight
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print("    ⏱️  ------ Stage 3 疊合耗時分解 ------")
    for label, dt in timings.items():
        print(f"    ⏱️  {label}: {dt:.1f} 秒")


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
    stage_timings = {}
    with _timed("TweakReg", stage_timings):
        _run_forgiving_tweakreg(asn_path, str(s3_dir))

    # 3. 執行疊合
    tweakreg_files = glob.glob(str(s3_dir / "*_tweakreg.fits"))
    with _timed("Coadd", stage_timings):
        _custom_median_coadd(tweakreg_files, final_output_path, s3_dir)

    total = stage_timings.get("TweakReg", 0.0) + stage_timings.get("Coadd", 0.0)
    print(f"  ⏱️  Stage 3 總耗時分解 → TweakReg: {stage_timings.get('TweakReg', 0.0):.1f}s | "
          f"Coadd: {stage_timings.get('Coadd', 0.0):.1f}s | 總計: {total:.1f}s")