from astroquery.mast import Observations
from astropy.coordinates import SkyCoord
import astropy.units as u

target_name = "SN 2023ixf"
print(f"🔭 正在透過天球座標解析，掃描 {target_name} 的 JWST 觀測資料...")

try:
    coord = SkyCoord.from_name(target_name)
except Exception as e:
    print(f"❌ 名稱解析失敗：{e}")
    exit()

obs_table = Observations.query_criteria(
    coordinates=coord,
    radius=0.05 * u.deg,
    obs_collection="JWST"
)

if len(obs_table) == 0:
    print("❌ 奇怪，座標範圍內找不到 JWST 資料。")
else:
    print(f"✅ 成功找到 {len(obs_table)} 筆 JWST 觀測紀錄！\n")
    
    combos = set()
    for row in obs_table:
        instrument = row['instrument_name']
        filt = row['filters']
        
        if instrument and filt: combos.add((instrument, filt))
            
    print("📊 這個星系目前擁有的儀器與濾鏡組合有：")
    
    for inst, filt in sorted(combos):
        print(f'{{"target": "{target_name}", "inst": "{inst}", "filt": "{filt}"}},')