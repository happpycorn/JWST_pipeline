import os
import glob
import time
from pathlib import Path
from astroquery.mast import Observations
from astropy.coordinates import SkyCoord
import astropy.units as u

try: from config import ROOT_DIR, DOWNLOAD_RETRIES
except ImportError:
    ROOT_DIR = Path("./")
    DOWNLOAD_RETRIES = 3

def download_uncal_data(target: str, task: dict) -> list:
    """
    根據 task 字典 (包含 proposal_id, instrument, filter) 下載 UNCAL 原始資料。
    回傳下載成功的 _uncal.fits 檔案路徑列表。
    """
    prop_id = str(task.get("proposal_id", "Unknown"))
    inst = str(task.get("instrument", "Unknown"))
    filt = str(task.get("filter", "Unknown"))
    
    print(f"  📦 準備獲取資料: Proposal [{prop_id}] | 儀器 [{inst}] | 波段 [{filt}]")
    
    # 建立該波段專屬的資料夾結構
    base_dir = Path(ROOT_DIR) / target / filt
    raw_dir = base_dir / "01_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    # 解析座標 (這裡可以使用寬容一點的半徑，因為只抓特定 Proposal)
    coord = SkyCoord.from_name(target)
    
    query_params = {
        "coordinates": coord,
        "radius": 3 * u.arcmin,
        "obs_collection": "JWST",
        "proposal_id": prop_id,
        "instrument_name": inst,
        "filters": filt
    }
    
    # 查詢與過濾
    obs_table = Observations.query_criteria(**query_params) # type: ignore
    if len(obs_table) == 0:
        print(f"  ⚠️ 找不到對應的觀測資料。")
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