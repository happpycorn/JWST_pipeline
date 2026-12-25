import os
import glob
import time
from pathlib import Path
from astroquery.mast import Observations
from astropy.coordinates import SkyCoord
from astropy.io import fits
import astropy.units as u

from core.optics import band_matches, select_band_files

try:
    from config import (
        ROOT_DIR, DOWNLOAD_RETRIES, DEFAULT_SEARCH_RADIUS_ARCMIN,
        TARGET_NAME_EXCLUDE_SUBSTRINGS, CROP_DEC_RANGE, EXCLUDE_FILE_PATTERNS,
        QUERY_RETRY_WAIT_SEC,
    )
except ImportError:
    ROOT_DIR = Path("./")
    DOWNLOAD_RETRIES = 3
    DEFAULT_SEARCH_RADIUS_ARCMIN = 3
    TARGET_NAME_EXCLUDE_SUBSTRINGS = ["OFF-FIELD"]
    CROP_DEC_RANGE = None
    EXCLUDE_FILE_PATTERNS = []
    QUERY_RETRY_WAIT_SEC = 30


def _exposure_dec(fits_path) -> float | None:
    """讀本地 uncal FITS 的 SCI 表頭拿這次曝光實際指向的 Dec (DEC_REF，缺的話退回 CRVAL2)。"""
    try:
        with fits.open(fits_path) as hdul:
            hdr = hdul['SCI'].header if 'SCI' in hdul else hdul[1].header
            return hdr.get('DEC_REF') or hdr.get('CRVAL2')
    except Exception:
        return None


def _filter_crop_and_excluded(file_list: list) -> list:
    """
    依 config.CROP_DEC_RANGE / EXCLUDE_OBS_IDS 過濾掉不相關的曝光——這兩份
    清單是空間裁切跟壞資料排除，跟 TARGET_NAME_EXCLUDE_SUBSTRINGS 的「排除
    整個 target/tile」是不同層級的過濾，在同一個地方一起做，Stage 1&2 就
    完全不用碰到這些檔案，省下的時間跟後面的 Stage 3 是一致的。
    """
    if not file_list:
        return file_list
    kept, n_crop, n_pat = [], 0, 0
    for f in file_list:
        name = os.path.basename(f)
        if EXCLUDE_FILE_PATTERNS and any(all(frag in name for frag in pat) for pat in EXCLUDE_FILE_PATTERNS):
            n_pat += 1
            continue
        if CROP_DEC_RANGE:
            dec = _exposure_dec(f)
            if dec is None or not (CROP_DEC_RANGE[0] <= dec <= CROP_DEC_RANGE[1]):
                n_crop += 1
                continue
        kept.append(f)
    if n_crop or n_pat:
        print(f"  🧹 空間裁切/壞資料排除：跳過 {n_crop} 筆裁切區外的曝光、"
              f"{n_pat} 筆命中排除 pattern {EXCLUDE_FILE_PATTERNS} 的曝光，剩下 {len(kept)} 筆。")
    return kept

def download_uncal_data(target: str, task: dict, search: dict = None) -> list:
    """
    根據 task 字典 (包含 proposal_id, instrument, filter) 下載 UNCAL 原始資料。

    search: scout.py 存在 pipeline_tasks.json 頂層的搜尋條件 ({"ra", "dec",
    "search_radius_arcmin"})，用來讓下載階段沿用 scout 階段「同一組」查詢座標
    與半徑，避免兩邊各自解析名字、各用各的半徑而查到不一致的結果集。
    若缺少 (舊格式 pipeline_tasks.json)，才退回自行解析 target 名稱。

    回傳下載成功的 _uncal.fits 檔案路徑列表。
    """
    # proposal_id 允許是列表：同一個天體常被多個計畫觀測，合起來下載才拿得到
    # 完整深度 (Terzan 5 的 F200W 單看 5502 只有 6.2 ks，加上 5381 是 52.6 ks)。
    # MAST 的 query_criteria 本來就吃列表，這裡只是別把它 str() 掉。
    prop_raw = task.get("proposal_id", "Unknown")
    prop_id = [str(x) for x in prop_raw] if isinstance(prop_raw, (list, tuple)) else str(prop_raw)
    inst = str(task.get("instrument", "Unknown"))
    filt = str(task.get("filter", "Unknown"))

    shown = ",".join(prop_id) if isinstance(prop_id, list) else prop_id
    print(f"  📦 準備獲取資料: Proposal [{shown}] | 儀器 [{inst}] | 波段 [{filt}]")

    # 建立該波段專屬的資料夾結構
    base_dir = Path(ROOT_DIR) / target / filt
    raw_dir = base_dir / "01_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    query_params = {
        "obs_collection": "JWST",
        "proposal_id": prop_id,
        "instrument_name": inst,
        "filters": filt
    }

    ra = search.get("ra") if search else None
    dec = search.get("dec") if search else None

    if ra is not None and dec is not None:
        # 沿用 scout 階段實際查到的座標與半徑，跟 pipeline_tasks.json 裡的統計數字保持一致。
        radius_arcmin = search.get("search_radius_arcmin") or DEFAULT_SEARCH_RADIUS_ARCMIN
        query_params["coordinates"] = SkyCoord(ra * u.deg, dec * u.deg)
        query_params["radius"] = radius_arcmin * u.arcmin
    elif search is None:
        # 舊格式 pipeline_tasks.json 沒有存座標，退回舊行為：自行解析 target 名稱。
        print(f"  ⚠️ pipeline_tasks.json 缺少座標資訊，改用 target 名稱重新解析 (建議用新版 scout.py 重新產生)。")
        query_params["coordinates"] = SkyCoord.from_name(target)
        query_params["radius"] = DEFAULT_SEARCH_RADIUS_ARCMIN * u.arcmin
    # 否則代表 scout 階段是純 proposal_id 查詢 (沒有座標)，這裡也不加座標條件，維持一致。

    # 查詢與過濾。
    #
    # 查詢跟下載一樣要重試：MAST 後端會間歇性故障 (實測遇過
    # RemoteServiceError: Cannot open database "CAOMv240" ... Login failed)，
    # 而這個例外原本會一路往上炸穿 main.py，讓「還沒輪到的波段」全部陪葬。
    # 一個瞬時的伺服器問題不該終結整批任務。
    obs_table = None
    for attempt in range(DOWNLOAD_RETRIES):
        try:
            obs_table = Observations.query_criteria(**query_params) # type: ignore
            break
        except Exception as e:
            print(f"  ❌ MAST 查詢失敗 (嘗試 {attempt + 1}/{DOWNLOAD_RETRIES}): {type(e).__name__}: {str(e)[:160]}")
            if attempt < DOWNLOAD_RETRIES - 1:
                wait = QUERY_RETRY_WAIT_SEC * (attempt + 1)   # 逐次拉長，等伺服器復原
                print(f"  🔄 {wait} 秒後重試...")
                time.sleep(wait)
    if obs_table is None:
        print(f"  🚨 MAST 查詢重試 {DOWNLOAD_RETRIES} 次仍失敗，跳過這個波段。")
        return []
    if len(obs_table) == 0:
        print(f"  ⚠️ 找不到對應的觀測資料。")
        return []

    # 依 config.TARGET_NAME_EXCLUDE_SUBSTRINGS 排除不想要的 target (背景校準
    # 空場 OFF-FIELD、或暫時不處理的 tile 如 N159S)：混進來會讓 Stage 3 的
    # WCS 畫布多出不相關的孤立區域，浪費時間也可能污染/拖垮最終疊合。
    before_n = len(obs_table)
    def _is_excluded_target(name):
        name_upper = str(name).upper()
        return any(sub.upper() in name_upper for sub in TARGET_NAME_EXCLUDE_SUBSTRINGS)
    obs_table = obs_table[[not _is_excluded_target(t) for t in obs_table["target_name"]]]
    if len(obs_table) < before_n:
        print(f"  🧹 依排除清單 {TARGET_NAME_EXCLUDE_SUBSTRINGS} 排除了 {before_n - len(obs_table)} 筆觀測。")
    if len(obs_table) == 0:
        print(f"  ⚠️ 套用排除清單後找不到對應的觀測資料。")
        return []

    # MAST 的 filters 條件只要其中一片濾鏡相符就回傳：查 F444W 會連 F444W;F470N
    # 一起拿到。這裡比對整組濾鏡，只留真正屬於這個波段的觀測。
    same_band = [band_matches(filt, f) for f in obs_table["filters"]]
    if not all(same_band):
        others = sorted({str(f) for f, ok in zip(obs_table["filters"], same_band) if not ok})
        print(f"  🚫 波段檢查 [{filt}]：排除 {same_band.count(False)} 筆濾鏡組合不同的觀測 {others}。")
        obs_table = obs_table[same_band]
    if len(obs_table) == 0:
        print(f"  ⚠️ 沒有濾鏡組合剛好是 {filt} 的觀測資料。")
        return []

    products = Observations.get_product_list(obs_table) # type: ignore
    uncal_products = Observations.filter_products(
        products, 
        productSubGroupDescription="UNCAL", 
        extension="fits"
    )
    
    if len(uncal_products) == 0:
        print(f"  ⚠️ 找不到 UNCAL 原始檔。")
        return []

    # 執行下載 (附帶重試機制以對抗網路瞬斷)
    for attempt in range(DOWNLOAD_RETRIES):
        try:
            print(f"  ⬇️ 正在下載 {len(uncal_products)} 筆檔案 (嘗試 {attempt + 1}/{DOWNLOAD_RETRIES})...")
            # flat=True 讓所有檔案直接存在 01_raw 下，不產生冗長的巢狀資料夾
            Observations.download_products(uncal_products, download_dir=str(raw_dir), flat=True)
            break # 下載成功，跳出重試迴圈
        except Exception as e:
            print(f"  ❌ 網路傳輸中斷: {e}")
            if attempt < DOWNLOAD_RETRIES - 1:
                print("  🔄 5 秒後重試...")
                time.sleep(5)
            else:
                print("  🚨 下載失敗次數過多，請檢查網路狀態。")
                return []

    # 驗證本地檔案
    downloaded_files = glob.glob(os.path.join(raw_dir, "*_uncal.fits"))
    print(f"  ✅ 成功確認本地端有 {len(downloaded_files)} 筆原始資料。")

    # 01_raw 可能留有以前下載的其他濾鏡檔案，用檔頭再確認一次。
    downloaded_files = select_band_files(downloaded_files, filt, indent="  ")
    downloaded_files = _filter_crop_and_excluded(downloaded_files)
    print()

    return downloaded_files