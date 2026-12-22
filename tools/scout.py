import os
import json
import argparse
import warnings
from collections import defaultdict

from astropy.coordinates import SkyCoord
from astropy.units import arcmin as u_arcmin
from astroquery.mast import Observations

warnings.simplefilter('ignore')

try: from config import DEFAULT_SEARCH_RADIUS_ARCMIN
except ImportError:
    print("⚠️ 找不到 config.py，將使用預設搜尋半徑 3 角分。")
    DEFAULT_SEARCH_RADIUS_ARCMIN = 3

def scout_target(target_name: str = None, radius_arcmin: float = DEFAULT_SEARCH_RADIUS_ARCMIN, proposal_id: str = None):
    if not target_name and not proposal_id:
        print("❌ 請至少提供 --target 或 --proposal 其中一項。")
        return

    query_params = {"obs_collection": "JWST"}
    ra_deg, dec_deg, search_radius = None, None, None

    if target_name:
        print(f"📡 正在解析天體座標: {target_name} ...")
        try:
            coord = SkyCoord.from_name(target_name)
        except Exception as e:
            print(f"❌ 名稱解析失敗，找不到 {target_name} 的座標：{e}")
            return
        ra_deg, dec_deg, search_radius = coord.ra.deg, coord.dec.deg, radius_arcmin
        query_params["coordinates"] = coord
        query_params["radius"] = radius_arcmin * u_arcmin

    if proposal_id:
        query_params["proposal_id"] = str(proposal_id)

    if target_name and proposal_id:
        print(f"🔭 正在向 MAST 伺服器查詢 JWST 觀測紀錄 (半徑 {radius_arcmin} 角分, Proposal {proposal_id}) ...")
    elif proposal_id:
        print(f"🔭 名稱解析已略過，直接依 Proposal {proposal_id} 向 MAST 伺服器查詢 JWST 觀測紀錄 ...")
    else:
        print(f"🔭 正在向 MAST 伺服器查詢 JWST 觀測紀錄 (半徑 {radius_arcmin} 角分) ...")

    obs_table = Observations.query_criteria(**query_params) # type: ignore
    
    if len(obs_table) == 0:
        print(f"查無符合條件的 JWST 資料。")
        return

    print(f"✅ 找到 {len(obs_table)} 筆原始觀測紀錄，正在進行分群彙整...")

    task_groups = defaultdict(lambda: {"num_exposures": 0, "total_exptime": 0.0})

    for row in obs_table:
        prop_id = str(row.get('proposal_id', 'Unknown'))
        inst = str(row.get('instrument_name', 'Unknown'))
        filt = str(row.get('filters', 'Unknown'))
        exptime = float(row.get('t_exptime', 0.0) or 0.0)

        if not inst or not filt or inst == '--' or filt == '--':
            continue
        
        if not (inst == "NIRCAM/IMAGE" or inst == "MIRI/IMAGE"):
            continue

        key = (prop_id, inst, filt)
        task_groups[key]["num_exposures"] += 1
        task_groups[key]["total_exptime"] += exptime

    task_list = []
    for (prop_id, inst, filt), stats in sorted(task_groups.items()):
        task_list.append({
            "proposal_id": prop_id,
            "instrument": inst,
            "filter": filt,
            "num_exposures": stats["num_exposures"],
            "total_exptime_sec": round(stats["total_exptime"], 1),
            "enabled": True  # 預設全部開啟，交由使用者手動審核關閉
        })

    output_data = {
        "target": target_name or f"Proposal {proposal_id}",
        # 把 scout 階段實際用來查詢的座標/半徑存下來，讓 downloader 直接沿用，
        # 不再自己重新解析名字、也不會用到跟這裡不一致的搜尋半徑。
        "ra": ra_deg,
        "dec": dec_deg,
        "search_radius_arcmin": search_radius,
        "generated_by": "JWST Scout Phase",
        "tasks": task_list
    }

    output_filename = "pipeline_tasks.json"
    with open(output_filename, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=4, ensure_ascii=False)

    print("\n" + "="*50)
    print(f"🎉 偵察完畢！共整理出 {len(task_list)} 組觀測任務。")
    print(f"📄 請打開 {output_filename} 審查任務，")
    print(f"   將不需要跑的任務把 'enabled' 改為 false。")
    print("="*50 + "\n")

if __name__ == "__main__":
    # example: jwst_env/bin/python tools/scout.py --target SN2024ggi
    # example: jwst_env/bin/python tools/scout.py --proposal 5114
    # example: jwst_env/bin/python tools/scout.py --target "LHA 120-N 159" --proposal 5114
    parser = argparse.ArgumentParser(description="JWST 觀測資料偵察兵 (Scout Phase)")
    parser.add_argument(
        "--target",
        type=str,
        default=None,
        help="目標天體名稱 (例如: SN2024ggi)，用於座標解析與範圍搜尋"
    )
    parser.add_argument(
        "--proposal",
        type=str,
        default=None,
        help="JWST 計畫編號 (例如: 5114)，可略過名稱解析直接查詢，避免天體名稱歧義"
    )
    parser.add_argument(
        "--radius",
        type=float,
        default=DEFAULT_SEARCH_RADIUS_ARCMIN,
        help="搜尋半徑 (角分)，僅在有提供 --target 時生效"
    )

    args = parser.parse_args()

    if not args.target and not args.proposal:
        parser.error("請至少提供 --target 或 --proposal 其中一項。")

    scout_target(args.target, args.radius, args.proposal)
