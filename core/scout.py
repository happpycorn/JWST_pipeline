"""查 MAST 上有哪些 JWST 影像，整理成任務檔給 main.py 用。"""

import json
import warnings
from collections import defaultdict
from pathlib import Path

from astropy import units as u
from astropy.coordinates import SkyCoord
from astroquery.mast import Observations

INSTRUMENTS = ("NIRCAM/IMAGE", "MIRI/IMAGE")


def scout(target=None, proposal=None, radius_arcmin=3, output="pipeline_tasks.json"):
    """寫出任務檔並回傳路徑。查不到資料時回傳 None，不動既有的檔案。

    target 是天體名稱，用來解析座標；proposal 是計畫編號。只給 proposal 時不加座標
    條件，可以避開天體名稱的歧義。
    """
    if not target and not proposal:
        raise ValueError("請至少提供天體名稱或計畫編號。")
    query = {"obs_collection": "JWST"}
    ra = dec = radius = None
    if target:
        print(f"📡 正在解析天體座標: {target} ...")
        coord = SkyCoord.from_name(target)
        ra, dec, radius = coord.ra.deg, coord.dec.deg, radius_arcmin
        query.update(coordinates=coord, radius=radius_arcmin * u.arcmin)
    if proposal:
        query["proposal_id"] = str(proposal)

    where = [f"半徑 {radius} 角分"] if target else []
    where += [f"Proposal {proposal}"] if proposal else []
    print(f"🔭 正在向 MAST 查詢 JWST 觀測紀錄 ({', '.join(where)}) ...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = Observations.query_criteria(**query)
    if len(found) == 0:
        print("查無符合條件的 JWST 資料。")
        return None
    print(f"✅ 找到 {len(found)} 筆原始觀測紀錄，正在進行分群彙整...")

    tasks = group_tasks(found)
    payload = {
        "target": target or f"Proposal {proposal}",
        # 下載階段沿用這裡實際查詢的座標與半徑，兩邊才不會查到不同的結果。
        "ra": ra,
        "dec": dec,
        "search_radius_arcmin": radius,
        "generated_by": "JWST Scout Phase",
        "tasks": tasks,
    }
    output = Path(output)
    output.write_text(json.dumps(payload, indent=4, ensure_ascii=False), encoding="utf-8")
    print(f"🎉 共整理出 {len(tasks)} 組觀測任務：{output}")
    print("   請把不需要的任務的 enabled 改成 false。")
    return output


def group_tasks(rows):
    """把觀測紀錄依計畫、儀器、濾鏡分組，加總曝光數與時間。"""
    groups = defaultdict(lambda: [0, 0.0])
    for row in rows:
        key = tuple(str(row.get(k, "")) for k in ("proposal_id", "instrument_name", "filters"))
        if key[1] not in INSTRUMENTS or key[2] in ("", "--"):
            continue
        groups[key][0] += 1
        groups[key][1] += float(row.get("t_exptime", 0.0) or 0.0)
    return [
        {
            "proposal_id": proposal,
            "instrument": instrument,
            "filter": band,
            "num_exposures": count,
            "total_exptime_sec": round(seconds, 1),
            "enabled": True,
        }
        for (proposal, instrument, band), (count, seconds) in sorted(groups.items())
    ]
