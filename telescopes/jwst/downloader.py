import glob
import os
import time
from pathlib import Path

import astropy.units as u
from astropy.coordinates import SkyCoord
from astroquery.mast import Observations

from config import ROOT_DIR
from telescopes.jwst.optics import band_matches, select_band_files
from telescopes.jwst.selection import Selection, drop_crop_and_bad, for_target
from telescopes.jwst.settings import (
    DEFAULT_SEARCH_RADIUS_ARCMIN,
    DOWNLOAD_RETRIES,
    QUERY_RETRY_WAIT_SEC,
)


def download_uncal_data(
    target: str, task: dict, search: dict | None = None, rules: Selection | None = None
) -> list:
    """
    根據 task 字典 (包含 proposal_id, instrument, filter) 下載 UNCAL 原始資料。

    search: telescopes/jwst/scout.py 存在 pipeline_tasks.json 頂層的搜尋條件 ({"ra", "dec",
    "search_radius_arcmin"})，用來讓下載階段沿用 scout 階段「同一組」查詢座標
    與半徑，避免兩邊各自解析名字、各用各的半徑而查到不一致的結果集。
    若缺少 (舊格式 pipeline_tasks.json)，才退回自行解析 target 名稱。

    rules 是挑檔規則，不給就依 target 去找 (見 telescopes/jwst/selection.py)。

    回傳下載成功的 _uncal.fits 檔案路徑列表。
    """
    rules = rules or for_target(target)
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
        "filters": filt,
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
        print(
            "  ⚠️ pipeline_tasks.json 缺少座標資訊，改用 target 名稱重新解析 (建議用 `python -m telescopes.jwst scout` 重新產生)。"
        )
        query_params["coordinates"] = SkyCoord.from_name(target)
        query_params["radius"] = DEFAULT_SEARCH_RADIUS_ARCMIN * u.arcmin
    # 否則代表 scout 階段是純 proposal_id 查詢 (沒有座標)，這裡也不加座標條件，維持一致。

    # 查詢與過濾。
    #
    # 查詢跟下載一樣要重試：MAST 後端會間歇性故障 (實測遇過
    # RemoteServiceError: Cannot open database "CAOMv240" ... Login failed)，
    # 而這個例外原本會一路往上炸穿 run.py，讓「還沒輪到的波段」全部陪葬。
    # 一個瞬時的伺服器問題不該終結整批任務。
    obs_table = None
    for attempt in range(DOWNLOAD_RETRIES):
        try:
            obs_table = Observations.query_criteria(**query_params)  # type: ignore
            break
        except Exception as e:
            print(
                f"  ❌ MAST 查詢失敗 (嘗試 {attempt + 1}/{DOWNLOAD_RETRIES}): {type(e).__name__}: {str(e)[:160]}"
            )
            if attempt < DOWNLOAD_RETRIES - 1:
                wait = QUERY_RETRY_WAIT_SEC * (attempt + 1)  # 逐次拉長，等伺服器復原
                print(f"  🔄 {wait} 秒後重試...")
                time.sleep(wait)
    if obs_table is None:
        print(f"  🚨 MAST 查詢重試 {DOWNLOAD_RETRIES} 次仍失敗，跳過這個波段。")
        return []
    if len(obs_table) == 0:
        print("  ⚠️ 找不到對應的觀測資料。")
        return []

    # 依 rules.exclude_targets 排除不想要的 target (背景校準
    # 空場 OFF-FIELD、或暫時不處理的 tile 如 N159S)：混進來會讓 Stage 3 的
    # WCS 畫布多出不相關的孤立區域，浪費時間也可能污染/拖垮最終疊合。
    before_n = len(obs_table)
    obs_table = obs_table[[not rules.drops_target(t) for t in obs_table["target_name"]]]
    if len(obs_table) < before_n:
        print(
            f"  🧹 依排除清單 {list(rules.exclude_targets)} 排除了 {before_n - len(obs_table)} 筆觀測。"
        )
    if len(obs_table) == 0:
        print("  ⚠️ 套用排除清單後找不到對應的觀測資料。")
        return []

    # MAST 的 filters 條件只要其中一片濾鏡相符就回傳：查 F444W 會連 F444W;F470N
    # 一起拿到。這裡比對整組濾鏡，只留真正屬於這個波段的觀測。
    same_band = [band_matches(filt, f) for f in obs_table["filters"]]
    if not all(same_band):
        others = sorted({str(f) for f, ok in zip(obs_table["filters"], same_band) if not ok})
        print(
            f"  🚫 波段檢查 [{filt}]：排除 {same_band.count(False)} 筆濾鏡組合不同的觀測 {others}。"
        )
        obs_table = obs_table[same_band]
    if len(obs_table) == 0:
        print(f"  ⚠️ 沒有濾鏡組合剛好是 {filt} 的觀測資料。")
        return []

    products = Observations.get_product_list(obs_table)  # type: ignore
    uncal_products = Observations.filter_products(
        products, productSubGroupDescription="UNCAL", extension="fits"
    )

    if len(uncal_products) == 0:
        print("  ⚠️ 找不到 UNCAL 原始檔。")
        return []

    # 執行下載 (附帶重試機制以對抗網路瞬斷)
    for attempt in range(DOWNLOAD_RETRIES):
        try:
            print(
                f"  ⬇️ 正在下載 {len(uncal_products)} 筆檔案 (嘗試 {attempt + 1}/{DOWNLOAD_RETRIES})..."
            )
            # flat=True 讓所有檔案直接存在 01_raw 下，不產生冗長的巢狀資料夾
            Observations.download_products(uncal_products, download_dir=str(raw_dir), flat=True)
            break  # 下載成功，跳出重試迴圈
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
    downloaded_files = drop_crop_and_bad(downloaded_files, rules)
    print()

    return downloaded_files
