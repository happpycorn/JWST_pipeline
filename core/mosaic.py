import os
import glob
import json
import time
import shutil
import hashlib
import warnings
import numpy as np
from pathlib import Path
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from astropy.io import fits
from astropy.stats import sigma_clip, mad_std

from jwst.associations.asn_from_list import asn_from_list
from jwst.pipeline import Image3Pipeline
from scipy.ndimage import distance_transform_edt
from jwst import datamodels

from astropy.wcs.utils import pixel_to_pixel
from reproject import reproject_interp
from reproject.mosaicking import find_optimal_celestial_wcs
from reproject.array_utils import sample_array_edges

import logging

from core.graph_bg_matcher import equalize_backgrounds
from core.optics import select_band_files

try:
    from config import ROOT_DIR, TWEAKREG_ABS_REFCAT, TWEAKREG_SNR_THRESHOLD, TWEAKREG_MINOBJ, TWEAKREG_SEARCHRAD, TWEAKREG_TOLERANCE, STPIPE_LOG_LEVEL, CHUNK_SIZE_LIMIT_MB, PIPELINE_MAX_WORKERS, TARGET_NAME_EXCLUDE_SUBSTRINGS, COADD_TMP_DIR, COADD_REPROJECT_WORKERS, CROP_DEC_RANGE, EXCLUDE_FILE_PATTERNS
except ImportError:
    ROOT_DIR = Path("./")
    TWEAKREG_ABS_REFCAT = 'GAIADR3'
    TWEAKREG_SNR_THRESHOLD = 5.0
    TWEAKREG_MINOBJ = 5
    TWEAKREG_SEARCHRAD = 15.0
    TWEAKREG_TOLERANCE = 1.5
    STPIPE_LOG_LEVEL = "ERROR"
    CHUNK_SIZE_LIMIT_MB = 4096
    PIPELINE_MAX_WORKERS = 3
    COADD_REPROJECT_WORKERS = 1
    COADD_TMP_DIR = Path("/tmp") / f"jwst_uid{os.getuid()}" / "coadd"
    CROP_DEC_RANGE = None
    EXCLUDE_FILE_PATTERNS = []
    TARGET_NAME_EXCLUDE_SUBSTRINGS = ["OFF-FIELD"]

# 必須排在上面的 config import 之後 —— 這行要讀 STPIPE_LOG_LEVEL。
logging.getLogger("stpipe").setLevel(getattr(logging, STPIPE_LOG_LEVEL, logging.ERROR))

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
    pipe3.tweakreg.tolerance = TWEAKREG_TOLERANCE        # type: ignore
    # 僅允許平移。實測過 'rshift' (旋轉+平移) 對 MIRI 那個星點分裂問題完全沒有
    # 影響 (位移量一模一樣)，所以維持原本的保守選擇，避免點源少時旋轉自由度發散。
    pipe3.tweakreg.fitgeometry = 'shift'  # type: ignore
    
    # 關閉其他官方疊合步驟，我們等一下自己做
    pipe3.outlier_detection.skip = True    # type: ignore
    pipe3.skymatch.skip = True           # type: ignore
    pipe3.resample.skip = True           # type: ignore
    pipe3.source_catalog.skip = True     # type: ignore
    
    pipe3.run(asn_path) # type: ignore

def _reproject_single_image(data, wcs_slice, wcs_out, shape_out, feather_pixels):
    """
    🧵 平行處理單位：把單一影像投影到共同輸出畫布 (資料本身 + 羽化權重各投影一次)，
    只回傳「這張圖實際覆蓋到的那一小塊」以及它在輸出畫布裡的位置 bounding box。
    刻意用「執行緒池」而不是行程池 —— reproject_interp 底層的重運算會釋放 GIL
    (實測 4 個執行緒可以拿到約 2.8 倍加速)，用執行緒可以直接把結果交回呼叫端，
    不需要像行程池那樣把大圖 pickle 搬進搬出行程邊界。

    🌟 效能關鍵：每張輸入圖 (單一 NIRCam amp 切片) 在整張 mosaic 輸出畫布裡其實
    只佔一小塊 (實測 N159 主體：單張約佔畫布 0.43%)，但如果直接對整張 shape_out
    (可能上億像素) 跑 reproject_interp，等於對「保證是 NaN」的天文數字量像素也
    做了一次昂貴的座標反轉+插值，768 張圖跑下來每張要價將近一小時、整個波段
    要三十幾天才跑得完 (實測結果)。做法借用 reproject.mosaicking.reproject_and_
    coadd 內部同樣的技巧 (sample_array_edges + pixel_to_pixel 取樣輸入圖邊緣，
    投影到輸出座標系算出 bounding box)：只在這個小範圍內做 reproject_interp。
    reproject_interp 是逐一輸出像素獨立計算 (不受 shape_out 大小影響)，所以這樣
    算出來的數值跟直接對整張畫布做完全一致，純粹省掉算 NaN 的無用功。

    🌟 記憶體關鍵 (跟上面的 CPU 優化是兩回事，別再搞混)：這裡回傳的是「小塊 +
    bbox」，不是貼回一張 shape_out 大小的 NaN 陣列。舊版雖然已經只在 bbox 內做
    投影，卻仍然把結果貼回全畫布才回傳，於是 CPU 省了、記憶體與 I/O 完全沒省：
    F115W 的 14955x16168 畫布單張 float32 就要 922 MiB，data + weight 一張圖
    1.8 GiB，768 張寫進暫存立方體是 1.35 TiB 的實際磁碟寫入 (NaN 的 bit pattern
    不是 0，檔案無法稀疏化，每一頁都真的落地)。那正是先前跑到第 173 張、寫滿
    312 GiB 之後被系統砍掉的主因。只回傳小塊之後，暫存量掉到原本的 0.5% 以下。

    回傳 (bbox, data_sub, weight_sub, 耗時秒數)；跟輸出畫布毫無重疊時 bbox 為 None。
    """
    t0 = time.perf_counter()

    # 計算有效像素的邊緣距離
    valid_mask = ~np.isnan(data) & (data != 0)
    dist_map = distance_transform_edt(valid_mask)

    # 轉換為 0.0 ~ 1.0 的漸層權重圖
    weight_map = np.clip(dist_map / feather_pixels, 0.0, 1.0) # type: ignore

    ny_out, nx_out = shape_out

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        # 取樣輸入圖四邊 (含頂點) 共 11 點/邊，投影到輸出座標系，抓出這張圖
        # 在輸出畫布裡的 bounding box。取樣邊緣而不是只取 4 個角，是為了在
        # WCS 有畸變、導致邊緣在輸出投影裡略微外凸時，box 依然完整涵蓋。
        edges = sample_array_edges(data.shape, n_samples=11)[::-1]
        edges_out = pixel_to_pixel(wcs_slice, wcs_out, *edges)[::-1]

        if np.any(np.isnan(edges_out)):
            # 極端情況 (WCS 轉換失敗) 才退回對整張畫布投影，正確性優先於速度。
            y_min, y_max, x_min, x_max = 0, ny_out, 0, nx_out
        else:
            PAD = 5  # 取樣點之間仍有間距，多留一點邊界保險
            y_min = max(0, int(np.floor(edges_out[0].min() + 0.5)) - PAD)
            y_max = min(ny_out, int(np.ceil(edges_out[0].max() + 0.5)) + PAD)
            x_min = max(0, int(np.floor(edges_out[1].min() + 0.5)) - PAD)
            x_max = min(nx_out, int(np.ceil(edges_out[1].max() + 0.5)) + PAD)

        if y_max <= y_min or x_max <= x_min:
            # 這張圖跟輸出畫布沒有重疊 (理論上不會發生)。
            return None, None, None, time.perf_counter() - t0

        slice_out = (slice(y_min, y_max), slice(x_min, x_max))
        wcs_out_sub = wcs_out[slice_out]
        shape_sub = (y_max - y_min, x_max - x_min)

        proj_data_sub, _ = reproject_interp((data, wcs_slice), wcs_out_sub, shape_out=shape_sub)
        proj_weight_sub, _ = reproject_interp((weight_map, wcs_slice), wcs_out_sub, shape_out=shape_sub)

    # 降成 float32 的時機刻意跟舊版一致 (舊版是在寫進 float32 立方體那一刻隱式
    # 降型)，兩邊都是 round-to-nearest，確保數值 bit-for-bit 相同。
    bbox = (y_min, y_max, x_min, x_max)
    return (bbox,
            proj_data_sub.astype(np.float32, copy=False),
            proj_weight_sub.astype(np.float32, copy=False),
            time.perf_counter() - t0)


def _store_identity(tweakreg_files: list, wcs_out, shape_out) -> str:
    """
    投影暫存的身分指紋。只要輸入檔案清單、輸出畫布尺寸或輸出 WCS 有任何變動，
    先前留下來的 .npy 就不能沿用 —— 例如改了排除清單、重跑過 TweakReg、或是
    畫布因為納入不同的 tile 而改變。用這個指紋擋掉「沿用到不相干的殘骸」。
    """
    h = hashlib.sha1()
    h.update("\n".join(sorted(os.path.basename(f) for f in tweakreg_files)).encode())
    h.update(repr(tuple(shape_out)).encode())
    h.update(str(wcs_out.to_header()).encode())
    return h.hexdigest()[:16]


def _load_projection_manifest(store_dir: Path, identity: str) -> dict:
    """
    讀取上一次中斷前已經投影完成的項目，回傳 {index: bbox or None}。

    指紋對不上、或根本沒有 manifest 時回傳空 dict (代表整份暫存作廢)。
    manifest 是逐行 JSON：就算寫到一半被砍，前面完整的行仍然讀得回來。
    寫入順序刻意是「先原子性寫完 .npy，才追加 manifest 這一行」，所以只要某
    一行存在，就保證它對應的 .npy 是完整的。
    """
    ident_path = store_dir / "identity.txt"
    manifest = store_dir / "boxes.jsonl"
    if not ident_path.exists() or not manifest.exists():
        return {}
    try:
        if ident_path.read_text().strip() != identity:
            return {}
    except Exception:
        return {}

    done = {}
    with open(manifest, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # 最後一行可能寫到一半就被砍
            i = rec.get("i")
            if i is None:
                continue
            bbox = rec.get("bbox")
            if bbox is not None:
                # 再確認檔案真的還在 (有人手動刪過就不能算數)
                if not (store_dir / f"d{i:05d}.npy").exists() or \
                   not (store_dir / f"w{i:05d}.npy").exists():
                    continue
                bbox = tuple(bbox)
            done[i] = bbox
    return done


def _save_npy_atomic(path: Path, arr) -> None:
    """
    先寫到 .tmp 再 rename。同一個檔案系統上的 rename 是原子操作，所以中途被砍
    只會留下一個沒人理的 .tmp，不會產生「看起來存在但內容截斷」的 .npy —— 那種
    檔案續跑時沿用下去會直接疊出壞資料。
    """
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


def _project_all_to_store(input_data, wcs_out, shape_out, store_dir: Path, timings: dict,
                          identity: str = "") -> list:
    """
    Stage 3 疊合第一階段：把每張圖投影到共同畫布，只把「它實際覆蓋到的小塊」
    落地到 store_dir，回傳每張圖的 bounding box 清單 (沒重疊的圖為 None)。

    刻意不再建立 (n_images, ny, nx) 的全畫布立方體 —— 那個立方體 99.5% 的內容
    是 NaN，F115W 一個波段就要 1.35 TiB 的磁碟寫入，是先前整個 Stage 3 跑不完
    的主因。改成逐張存小塊之後，同一批資料的暫存量只剩十幾 GB。
    """
    n_images = len(input_data)

    # 🌟 設定邊緣羽化的漸層寬度 (單位: 像素)
    FEATHER_PIXELS = 15.0

    boxes = [None] * n_images
    reproject_total_time = 0.0
    bytes_written = 0

    # 🌟 斷點續傳：投影是 Stage 3 最花時間的一步 (F115W 實測 80 分鐘)，而這台
    # 機器會無預警重開機。沿用上次已經完成的部分，只跑還沒做的。
    done = _load_projection_manifest(store_dir, identity) if identity else {}
    for i, bbox in done.items():
        if 0 <= i < n_images:
            boxes[i] = bbox
    todo = [i for i in range(n_images) if i not in done]
    if done:
        print(f"    💾 偵測到投影暫存：{len(done)} 張已完成、直接沿用，剩下 {len(todo)} 張要投影。")
    # 已完成的那幾張原始資料現在就可以放掉，不必等投影迴圈跑到它們。
    for i in done:
        if 0 <= i < n_images:
            input_data[i] = None

    manifest_f = open(store_dir / "boxes.jsonl", "a")

    # 用執行緒池平行跑，每張圖各自存成獨立檔案，彼此互不干擾，逐張累計計時，
    # 避免洗版，最後印一次平均。
    n_workers = max(1, int(COADD_REPROJECT_WORKERS))
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = {
            executor.submit(_reproject_single_image, input_data[i][0], input_data[i][1],
                            wcs_out, shape_out, FEATHER_PIXELS): i
            for i in todo
        }
        with tqdm(total=len(futures), desc="    [投影與羽化]", leave=False) as pbar:
            for future in as_completed(futures):
                # 🌟 用 pop() 而不是單純索引：Future 物件在完成後，只要還被
                # futures 這個 dict 參照著，它算出來的陣列就不會被回收。現在
                # 每張只剩幾 MB (不再是整張 ~900MB 的全畫布)，但 768 張累積
                # 起來一樣可觀，所以維持 pop 的寫法。
                i = futures.pop(future)
                bbox, data_sub, weight_sub, dt = future.result()
                reproject_total_time += dt
                pbar.update(1)

                # 🌟 這張圖投影完就把它的原始資料放掉。equalize_backgrounds 回傳的
                # 768 張全解析度影像 (連同各自的 gwcs) 進到這裡時就已經佔了將近
                # 10GB，如果整輪跑完才一次釋放，等於全程頂著這個水位在 swap 上做
                # 事 (實測每張從 5.1 秒被拖慢到 8.7 秒，而且離 OOM 只剩幾百 MB)。
                # 改成邊做邊放，記憶體會隨著進度一路降下來。
                # 註：這裡是直接改動呼叫端傳進來的 list，呼叫端投影後不會再用它。
                input_data[i] = None

                if bbox is not None:
                    # 先把兩個 .npy 原子性寫完，再追加 manifest 這一行，順序不能
                    # 反 —— manifest 有這一行就代表對應的 .npy 一定完整。
                    _save_npy_atomic(store_dir / f"d{i:05d}.npy", data_sub)
                    _save_npy_atomic(store_dir / f"w{i:05d}.npy", weight_sub)
                    bytes_written += data_sub.nbytes + weight_sub.nbytes
                    boxes[i] = bbox

                manifest_f.write(json.dumps({"i": i, "bbox": list(bbox) if bbox else None}) + "\n")
                manifest_f.flush()
                os.fsync(manifest_f.fileno())
                del bbox, data_sub, weight_sub

    manifest_f.close()

    timings["投影與羽化 (reproject_interp)"] = timings.get("投影與羽化 (reproject_interp)", 0.0) + reproject_total_time
    n_done = len(todo)
    avg_per_image = reproject_total_time / n_done if n_done else 0.0
    print(f"    ⏱️  [投影與羽化] 耗時 {reproject_total_time:.1f} 秒 "
          f"(本次投影 {n_done} 張，平均 {avg_per_image:.2f} 秒/張；沿用 {len(done)} 張)")
    total_bytes = sum(p.stat().st_size for p in store_dir.glob("*.npy"))
    print(f"    💾 投影暫存共 {total_bytes / 1024 ** 3:.1f} GB 落地於 {store_dir} "
          f"(本次新增 {bytes_written / 1024 ** 3:.1f} GB)")

    return boxes


def _max_images_per_band(boxes: list, ny: int, h: int) -> int:
    """算出「切成高度 h 的橫帶之後，單一橫帶最多會跟幾張圖的 bounding box 相交」。"""
    n_bands = (ny + h - 1) // h
    if n_bands <= 0:
        return 0
    # 差分陣列：每張圖只在自己涵蓋的橫帶區間 +1，最後 cumsum 一次就拿到每帶張數。
    delta = np.zeros(n_bands + 1, dtype=np.int64)
    for b in boxes:
        if b is None:
            continue
        delta[b[0] // h] += 1
        delta[(b[1] - 1) // h + 1] -= 1
    return int(np.cumsum(delta)[:n_bands].max())


def _pick_stack_chunk_size(boxes: list, ny: int, nx: int, budget_mb: int):
    """
    挑一個疊合橫帶高度，讓峰值記憶體落在 budget_mb 以內。

    舊版寫死 chunk_size=100 並且每帶都攤開全部 768 張圖，光 data_chunk 就是
    (768, 100, 14955) float32 = 4.28 GB，加上 weight 與 sigma_clip 的暫存，在
    11 GB 的機器上必定 OOM。現在每帶只會用到「真的跟這帶重疊」的那幾張圖，
    張數由 bounding box 決定，所以帶高可以反過來從記憶體預算回推。
    """
    budget_bytes = max(1, int(budget_mb)) * 1024 ** 2
    # data cube + weight cube 各 4 bytes/像素，再加上 sigma_clip 產生的 masked
    # array (資料副本 4 bytes + mask 1 byte)，整體抓 4 倍 data cube 當預估。
    OVERHEAD_FACTOR = 4

    candidates = (400, 200, 100, 50, 25, 10, 5, 2, 1)
    for h in candidates:
        eff_h = min(h, ny)
        m = _max_images_per_band(boxes, ny, h)
        need = OVERHEAD_FACTOR * m * eff_h * nx * 4
        if need <= budget_bytes or h == candidates[-1]:
            return h, m, need
    return 1, 0, 0


def _stack_from_store(boxes: list, store_dir: Path, shape_out, timings: dict):
    """
    Stage 3 疊合第二階段：逐橫帶做加權 Kappa-Sigma 疊合，回傳 (影像, footprint)。
    """
    ny, nx = shape_out

    array_final = np.full((ny, nx), np.nan, dtype=np.float32)
    footprint_final = np.zeros((ny, nx), dtype=bool)

    chunk_size, max_per_band, est_bytes = _pick_stack_chunk_size(boxes, ny, nx, CHUNK_SIZE_LIMIT_MB)
    print(f"    🧮 疊合橫帶高度 {chunk_size} 列 (單帶最多 {max_per_band} 張重疊，"
          f"峰值記憶體預估 {est_bytes / 1024 ** 2:.0f} MB / 上限 {CHUNK_SIZE_LIMIT_MB} MB)。")

    n_chunks = 0
    stacking_total_time = 0.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)

        for y_start in tqdm(range(0, ny, chunk_size), desc="    [疊圖進度]"):
            chunk_t0 = time.perf_counter()
            y_end = min(y_start + chunk_size, ny)

            # 🌟 只挑 bounding box 跟這個橫帶有交集的圖。其餘的圖在這一帶整片
            # 都是 NaN，而 sigma_clip 會自動把 NaN 視為 masked、np.nansum 也把
            # NaN 當 0、np.any(~isnan) 對它恆為 False —— 所以把它們排除掉對結果
            # 沒有任何影響。這正是這次改寫能同時省記憶體又不動到數值的關鍵。
            sel = [i for i, b in enumerate(boxes)
                   if b is not None and b[0] < y_end and b[1] > y_start]

            if not sel:
                # 這一帶完全沒有資料，array_final 維持 NaN、footprint 維持 False。
                n_chunks += 1
                stacking_total_time += time.perf_counter() - chunk_t0
                continue

            h = y_end - y_start
            data_chunk = np.full((len(sel), h, nx), np.nan, dtype=np.float32)
            weight_chunk = np.full((len(sel), h, nx), np.nan, dtype=np.float32)

            for k, i in enumerate(sel):
                y0, y1, x0, x1 = boxes[i]
                ry0, ry1 = max(y0, y_start), min(y1, y_end)
                # mmap_mode='r' 讓我們只讀這張圖落在本橫帶的那幾列，不必把
                # 整塊小圖載進來。
                d = np.load(store_dir / f"d{i:05d}.npy", mmap_mode='r')
                w = np.load(store_dir / f"w{i:05d}.npy", mmap_mode='r')
                data_chunk[k, ry0 - y_start:ry1 - y_start, x0:x1] = d[ry0 - y0:ry1 - y0, :]
                weight_chunk[k, ry0 - y_start:ry1 - y_start, x0:x1] = w[ry0 - y0:ry1 - y0, :]
                del d, w

            # 沿 Z 軸尋找並剔除極端值
            clipped_data = sigma_clip(
                data_chunk, sigma=3.0, maxiters=3, axis=0, masked=True, stdfunc=mad_std,
            )

            if isinstance(clipped_data, tuple):
                clipped_data = clipped_data[0]

            # 建立有效像素遮罩 (未被剔除 且 不是 NaN 的像素)
            valid_mask = ~clipped_data.mask & ~np.isnan(data_chunk) # type: ignore

            # 🌟 加權平均 (Weighted Average)
            weighted_sum = np.nansum(data_chunk * weight_chunk * valid_mask, axis=0)
            sum_of_weights = np.nansum(weight_chunk * valid_mask, axis=0)

            # 避免除以 0 的錯誤
            valid_pixels = sum_of_weights > 0

            chunk_result = np.full((h, nx), np.nan)
            chunk_result[valid_pixels] = weighted_sum[valid_pixels] / sum_of_weights[valid_pixels]

            # 填入最終畫布
            array_final[y_start:y_end, :] = chunk_result

            # 這個 chunk 裡「至少有一張輸入圖覆蓋到」的像素，逐 chunk 累積。
            footprint_final[y_start:y_end, :] = np.any(~np.isnan(data_chunk), axis=0)

            del data_chunk, weight_chunk, clipped_data, valid_mask, weighted_sum, sum_of_weights

            n_chunks += 1
            stacking_total_time += time.perf_counter() - chunk_t0

    timings["Sigma-Clip 疊合"] = timings.get("Sigma-Clip 疊合", 0.0) + stacking_total_time
    print(f"    ⏱️  [Sigma-Clip 疊合] 耗時 {stacking_total_time:.1f} 秒 (共 {n_chunks} 個 chunks)")

    return array_final, footprint_final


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

    # 暫存刻意放在 COADD_TMP_DIR (原生 Linux 檔案系統)，不能放 s3_dir (它在
    # ROOT_DIR 底下，通常是 WSL 掛載的 Windows 磁碟機，走 9p 協定，numpy 對
    # 這種大陣列在 9p 掛載點上會直接丟 I/O error)。用 output 檔名當子目錄名稱，
    # 避免不同濾鏡的暫存互相覆蓋；開跑前先清乾淨，免得沿用到上一次跑到一半被
    # 砍掉留下的殘骸。
    tmp_dir = Path(COADD_TMP_DIR) / f"{Path(output_path).stem}_coadd_tmp"

    # 🌟 只有在「指紋對不上」時才清掉暫存。指紋一致代表上次是同一批輸入、同一張
    # 畫布，中途留下來的投影結果可以直接續用 (投影是整個 Stage 3 最貴的一步)。
    identity = _store_identity(tweakreg_files, wcs_out, shape_out)
    if not _load_projection_manifest(tmp_dir, identity):
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    (tmp_dir / "identity.txt").write_text(identity)

    # 2. 投影與羽化，結果逐張落地成小塊
    boxes = _project_all_to_store(input_data, wcs_out, shape_out, tmp_dir, timings, identity)

    # 🌟 投影完就把原始切片放掉：768 張全解析度影像加上各自的 gwcs 常駐約 3 GB，
    # 疊合階段完全用不到，留著只是白白壓縮後面的記憶體餘裕。
    input_data.clear()
    del input_data

    print("    ✨ 執行加權 Kappa-Sigma 疊合...")

    # 3. 逐橫帶疊合
    array_final, footprint_final = _stack_from_store(boxes, tmp_dir, shape_out, timings)

    array_final[~footprint_final] = np.nan

    # 4. 儲存結果
    header_out = wcs_out.to_header()
    fits.writeto(output_path, array_final, header_out, overwrite=True)
    print(f"    💾 高品質加權疊合影像已儲存至: {Path(output_path).name}")

    # 疊合成功才清掉暫存 (資料已經寫進最終的 output_path 了)。中途失敗的話刻意
    # 留著，方便事後檢查；反正下一次開跑會先清乾淨。
    shutil.rmtree(tmp_dir, ignore_errors=True)

    print("    ⏱️  ------ Stage 3 疊合耗時分解 ------")
    for label, dt in timings.items():
        print(f"    ⏱️  {label}: {dt:.1f} 秒")


def _get_target_name(fits_path) -> str:
    """讀本地 FITS 檔頭的 TARGPROP，用來在不重新查 MAST 的情況下判斷這張圖屬於哪個 target/tile。"""
    try:
        with fits.open(fits_path) as hdul:
            return str(hdul[0].header.get('TARGPROP', ''))
    except Exception:
        return ''


def _filter_excluded_targets(file_list: list) -> list:
    """
    依 config.TARGET_NAME_EXCLUDE_SUBSTRINGS 過濾掉不想要的 target/tile (例如
    N159S)。跟 downloader.py 下載階段用的是同一份排除清單，確保「下載時排除的」
    跟「Stage 3 疊合時排除的」是同一組規則，不會兩邊各自認定不一致。
    """
    if not TARGET_NAME_EXCLUDE_SUBSTRINGS or not file_list:
        return file_list
    kept, excluded_count = [], 0
    for f in file_list:
        name = _get_target_name(f).upper()
        if any(sub.upper() in name for sub in TARGET_NAME_EXCLUDE_SUBSTRINGS):
            excluded_count += 1
        else:
            kept.append(f)
    if excluded_count:
        print(f"    🧹 依排除清單 {TARGET_NAME_EXCLUDE_SUBSTRINGS} 過濾掉 {excluded_count} 筆檔案。")
    return kept


def _filter_crop_and_excluded(file_list: list) -> list:
    """
    依 config.CROP_DEC_RANGE / EXCLUDE_OBS_IDS 過濾掉不相關/已知有問題的檔案，
    跟 downloader.py 下載階段用的是同一份設定。這裡再做一次是因為既有的
    cal/tweakreg 檔案可能是在這兩個設定值出現「之前」就已經跑完 Stage 1&2
    的 (例如 Terzan 5 的 F115W)，靠下載階段那次過濾攔不住，得在 Stage 3
    的輸入這裡再把關一次。
    """
    if not file_list or (not CROP_DEC_RANGE and not EXCLUDE_FILE_PATTERNS):
        return file_list
    kept, n_crop, n_pat = [], 0, 0
    for f in file_list:
        name = os.path.basename(f)
        if EXCLUDE_FILE_PATTERNS and any(all(frag in name for frag in pat) for pat in EXCLUDE_FILE_PATTERNS):
            n_pat += 1
            continue
        if CROP_DEC_RANGE:
            try:
                hdr = fits.getheader(f, ('SCI', 1))
                dec = hdr.get('DEC_REF') or hdr.get('CRVAL2')
            except Exception:
                dec = None
            if dec is None or not (CROP_DEC_RANGE[0] <= dec <= CROP_DEC_RANGE[1]):
                n_crop += 1
                continue
        kept.append(f)
    if n_crop or n_pat:
        print(f"    🧹 空間裁切/壞資料排除：跳過 {n_crop} 筆裁切區外的檔案、"
              f"{n_pat} 筆命中排除 pattern {EXCLUDE_FILE_PATTERNS} 的檔案，剩下 {len(kept)} 筆。")
    return kept


def select_stack_inputs(file_list: list, filt: str) -> list:
    """
    挑出真正該疊進 filt 成品的檔案：濾鏡相符、不在目標排除清單、在裁切範圍內、
    不是已知壞檔。所有會疊合切片的步驟 (Stage 3 與 Stage 3.5 self-blur) 都要用
    這一個入口，否則前一步排除的檔案會在下一步重新疊合時又被放回來。
    """
    kept = select_band_files(file_list, filt)
    kept = _filter_excluded_targets(kept)
    return _filter_crop_and_excluded(kept)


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

    # 1. 抓取 S2 的檔案並建立關聯表 (Association)，先套用 target 排除清單
    # (例如只留 N159 主體、排除 N159S)，不想要的 tile 從一開始就不會進 TweakReg。
    all_cal_files = glob.glob(str(s2_dir / "*_cal.fits"))
    cal_files = select_stack_inputs(all_cal_files, filt)
    if not cal_files:
        print(f"    ⚠️ 在 {s2_dir} 找不到 _cal.fits 檔案 (或都被排除清單濾掉了)。")
        return

    stage_timings = {}

    # 2. 執行 WCS 校準 —— 如果 s3_dir 已經有 _tweakreg.fits (例如上次疊合階段
    # 中途失敗，但 TweakReg 本身其實跑完了)，直接沿用，不要浪費時間重跑這個
    # 動輒要價幾十分鐘到幾小時的步驟。
    #
    # 🌟 但沿用之前一定要確認「數量對得上」：TweakReg 會去抓遠端 GAIA 星表
    # (gsss.stsci.edu 的 VO 服務)，那個服務實測會間歇性回傳 HTML 錯誤頁而不是
    # CSV，害整個 Image3Pipeline 中途拋例外。如果它剛好在寫出部分結果之後才掛，
    # 這裡若只看「有沒有檔案」就沿用，會拿一組不完整的輸入去疊合，而且完全不會
    # 報錯 —— 疊出來的圖就這樣少了一塊。數量用「未經排除清單過濾」的 cal 檔數
    # 比對，因為 TweakReg 是對全部 cal 檔跑的，排除清單是疊合階段才套用的。
    existing_tweakreg = glob.glob(str(s3_dir / "*_tweakreg.fits"))
    if existing_tweakreg:
        # 用「檔名一一對應」而不是單純比數量：TweakReg 是對排除清單過濾後的
        # cal_files 跑的，但歷史上 (排除清單還沒加進來時) 產生的舊結果是對全部
        # cal 檔跑的，兩種情況的檔案數不一樣，光比數字會誤判。逐一確認「這次要
        # 疊的每張 cal 都有對應的 tweakreg」才是真正要的條件。
        have = {os.path.basename(p) for p in existing_tweakreg}
        need = {os.path.basename(p).replace("_cal.fits", "_tweakreg.fits") for p in cal_files}
        missing = need - have
        if missing:
            print(f"    ⚠️ 既有的 _tweakreg.fits 少了 {len(missing)} 筆 (這次要疊的 {len(need)} 張裡)，"
                  f"上次 TweakReg 應該是中途失敗，重跑 TweakReg。")
            existing_tweakreg = []

    if existing_tweakreg:
        print(f"    ⏭️ 偵測到 {len(existing_tweakreg)} 筆已存在的 _tweakreg.fits，跳過 TweakReg，直接沿用既有結果。")
    else:
        asn_filename = "l3_asn.json"
        asn_path = str(s2_dir / asn_filename)

        asn = asn_from_list(cal_files, product_name=f"{target}_{filt}_final")
        with open(asn_path, 'w') as f:
            _, serialized = asn.dump()
            f.write(serialized)

        with _timed("TweakReg", stage_timings):
            _run_forgiving_tweakreg(asn_path, str(s3_dir))

    # 3. 執行疊合，一樣套用 target 排除清單 (涵蓋「TweakReg 之前沒濾掉、但這次
    # 沿用了舊 tweakreg 結果」的情況，例如 F115W 這種舊結果混雜兩個 tile 的檔案)
    tweakreg_files = glob.glob(str(s3_dir / "*_tweakreg.fits"))
    tweakreg_files = select_stack_inputs(tweakreg_files, filt)
    with _timed("Coadd", stage_timings):
        _custom_median_coadd(tweakreg_files, final_output_path, s3_dir)

    total = stage_timings.get("TweakReg", 0.0) + stage_timings.get("Coadd", 0.0)
    print(f"  ⏱️  Stage 3 總耗時分解 → TweakReg: {stage_timings.get('TweakReg', 0.0):.1f}s | "
          f"Coadd: {stage_timings.get('Coadd', 0.0):.1f}s | 總計: {total:.1f}s")
