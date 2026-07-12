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

def scout_target(target_name: str, radius_arcmin: float = DEFAULT_SEARCH_RADIUS_ARCMIN):
    print(f"📡 正在解析天體座標: {target_name} ...")
    try:
        coord = SkyCoord.from_name(target_name)
    except Exception as e:
        print(f"❌ 名稱解析失敗，找不到 {target_name} 的座標：{e}")
        return

    print(f"🔭 正在向 MAST 伺服器查詢 JWST 觀測紀錄 (半徑 {radius_arcmin} 角分) ...")

    query_params = {
        "coordinates": coord,
        "radius": radius_arcmin * u_arcmin,
        "obs_collection": "JWST"
    }

    obs_table = Observations.query_criteria(**query_params) # type: ignore
    
    if len(obs_table) == 0:
        print(f"座標範圍內找不到任何 JWST 資料。")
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
        "target": target_name,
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
    # example: python scout.py --target SN2024ggi
    parser = argparse.ArgumentParser(description="JWST 觀測資料偵察兵 (Scout Phase)")
    parser.add_argument(
        "--target", 
        type=str, 
        required=True, 
        help="目標天體名稱 (例如: SN2024ggi)"
    )
    parser.add_argument(
        "--radius", 
        type=float, 
        default=DEFAULT_SEARCH_RADIUS_ARCMIN, 
        help="搜尋半徑 (角分)"
    )
    
    args = parser.parse_args()
    
    scout_target(args.target, args.radius)