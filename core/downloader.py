import os
import glob
import time
from pathlib import Path
from astroquery.mast import Observations
from astropy.coordinates import SkyCoord
import astropy.units as u

try: from config import ROOT_DIR, DOWNLOAD_RETRIES, DEFAULT_SEARCH_RADIUS_ARCMIN, TARGET_NAME_EXCLUDE_SUBSTRINGS
except ImportError:
    ROOT_DIR = Path("./")
    DOWNLOAD_RETRIES = 3
    DEFAULT_SEARCH_RADIUS_ARCMIN = 3
    TARGET_NAME_EXCLUDE_SUBSTRINGS = ["OFF-FIELD"]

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

    # 查詢與過濾
    obs_table = Observations.query_criteria(**query_params) # type: ignore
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
    print(f"  ✅ 成功確認本地端有 {len(downloaded_files)} 筆原始資料。\n")
    
    return downloaded_files