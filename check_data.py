from astroquery.mast import Observations

target_name = "NGC 4781"
print(f"🔭 正在透過天球座標解析，掃描 {target_name} 的 JWST 觀測資料...")

# 1. 使用 query_object 自動轉換座標，搜索半徑設為 0.05 度
obs_table = Observations.query_object(target_name, radius="0.05 deg")

# 2. 從中只挑出 JWST 的資料
mask = obs_table['obs_collection'] == 'JWST'
jwst_obs = obs_table[mask]

if len(jwst_obs) == 0:
    print("❌ 奇怪，座標範圍內還是找不到 JWST 資料。")
else:
    print(f"✅ 成功找到 {len(jwst_obs)} 筆 JWST 觀測紀錄！\n")
    
    # 3. 把資料庫裡真正存在的儀器與濾鏡組合印出來
    combos = set()
    for row in jwst_obs:
        instrument = row['instrument_name']
        filt = row['filters']
        combos.add(f"{instrument} + {filt}")
        
    print("📊 這個星系目前擁有的儀器與濾鏡組合有：")
    for combo in sorted(combos):
        print(f"  - {combo}")