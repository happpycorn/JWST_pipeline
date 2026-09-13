import os
import json
from pathlib import Path

# ⚠️ config 必須在任何 core.* 之前 import：它會設定 CRDS_PATH / CRDS_SERVER_URL，
# 而 core 底下的模組一 import 就會把 jwst (連帶 crds) 拉進來，crds 是在 import
# 當下就讀走環境變數的，順序顛倒的話設定不會生效。
import config  # noqa: F401

# 引入我們寫好的核心模組
from core.downloader import download_uncal_data
from core.pipeline12 import run_stages_1_and_2
from core.mosaic import run_stage_3
from core.destripe_selfblur import run_selfblur_refine
from core.deconv import make_theoretical_psf, run_deconv
from core.cleanup import cleanup_band

def deconvolve_band(target, task):
    """對這個波段剛疊好的成品做解捲積，PSF 用 STPSF 算的理論 PSF。"""
    filt = task["filter"]
    s3_dir = Path(config.ROOT_DIR) / target / filt / "04_stage3"
    products = sorted(s3_dir.glob("*final_i2d.fits"))
    if not products:
        print(f"    ⏭️ {s3_dir} 裡找不到疊合成品，跳過解捲積。")
        return

    image = products[0]
    out_dir = Path(config.ROOT_DIR) / target / filt / "05_deconv"
    out_dir.mkdir(parents=True, exist_ok=True)
    psf_path = out_dir / f"psf_{filt}_theory.fits"

    print(f"\n🔬 Stage 7: {filt} 解捲積 (理論 PSF)")
    make_theoretical_psf(task["instrument"], filt, image, psf_path)
    run_deconv(image, out_dir=out_dir, num_iter=config.DECONV_ITERATIONS,
               psf_path=psf_path)


def load_tasks(json_path="pipeline_tasks.json"):
    if not os.path.exists(json_path):
        print(f"❌ 找不到 {json_path}！請先執行 `python tools/scout.py --target 你的天體`")
        return None
        
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def run_main():
    print("🚀 啟動 JWST 企業級管線...")
    
    # 1. 讀取作戰清單
    data = load_tasks()
    if not data: return
    
    target = data.get("target")
    tasks = data.get("tasks", [])
    # scout 階段實際用來查詢的座標/半徑。若 pipeline_tasks.json 是舊格式 (沒有這些
    # 欄位)，search 設為 None，讓 downloader 退回自行解析 target 名稱的舊行為；
    # 新格式底下 ra/dec 為 None 則代表當初是純 proposal_id 查詢，不加座標條件。
    search = {
        "ra": data.get("ra"),
        "dec": data.get("dec"),
        "search_radius_arcmin": data.get("search_radius_arcmin"),
    } if "ra" in data else None
    
    # 過濾出 enabled 為 True 的任務
    active_tasks = [t for t in tasks if t.get("enabled") is True]
    
    if not active_tasks:
        print("💨 所有任務皆為 disabled，無需執行。")
        return
        
    print(f"🎯 目標天體: {target}")
    print(f"📋 共攔截到 {len(tasks)} 筆任務，其中 {len(active_tasks)} 筆已啟用等待執行。\n")
    print("="*50)

    # 2. 依照任務清單調度各個模組
    for idx, task in enumerate(active_tasks):
        prop_id = task['proposal_id']
        inst = task['instrument']
        filt = task['filter']
        
        print(f"▶️ [任務 {idx+1}/{len(active_tasks)}] 開始處理 {filt} ({inst} / Prop: {prop_id})")
        
        # 步驟 A: 強韌下載 (自帶斷點續傳與重試)
        uncal_files = download_uncal_data(target, task, search)
        
        if not uncal_files:
            print(f"⏭️ 缺少檔案，跳過此任務。\n")
            continue
            
        # 步驟 B: Stage 1 & 2 (包含高階 Background2D 1/f 去雜訊)
        result = run_stages_1_and_2(target, task, uncal_files)
        if isinstance(result, tuple) and result[0] == 0:
            print(f"⛔ {filt} 的 Stage 1&2 全部失敗（{result[1]} 個檔案），"
                  f"跳過後續步驟。\n")
            continue
        
        # 步驟 C: 客製化 Stage 3 (TweakReg 寬容對齊 + 中位數畫布疊合)
        run_stage_3(target, task)

        # 步驟 C.5: Stage 3.5 self-blur 去條紋 (標準 1/f 堆疊的第三層；
        # SIRS 在 Detector1 顧源頭，這裡收成品前的高頻殘留)。刻意放在解捲積
        # 之前 —— 解捲積吃的是這一步更新後的成品。詳見 core/destripe_selfblur.py。
        if config.SELFBLUR_ENABLED:
            try:
                run_selfblur_refine(target, task)
            except Exception as exc:
                print(f"    ⚠️ {filt} self-blur 失敗，保留未去條紋的成品繼續: "
                      f"{type(exc).__name__}: {exc}")

        # 步驟 D: 解捲積 (理論 PSF)
        # 刻意放在 Stage 3 之後、跨波段對齊之前：對齊會重投影並內插，先解捲積
        # 才是在原生取樣上做，核心與資料的對應最單純。
        if config.DECONV_ENABLED:
            try:
                deconvolve_band(target, task)
            except Exception as exc:
                # 解捲積失敗不該讓整條管線停下 —— Stage 3 的成品已經產出了，
                # 它才是後續所有步驟真正依賴的東西。
                print(f"    ⚠️ {filt} 解捲積失敗，保留疊合成品繼續: "
                      f"{type(exc).__name__}: {exc}")

        # 步驟 E: 清掉不再需要的中繼檔 (刻意排在解捲積之後，確定成品都產出了)
        if config.CLEANUP_AFTER_BAND:
            try:
                cleanup_band(target, filt, dry_run=config.CLEANUP_DRY_RUN)
            except Exception as exc:
                print(f"    ⚠️ {filt} 清理失敗，中繼檔原樣保留: "
                      f"{type(exc).__name__}: {exc}")

        print(f"✅ 波段 {filt} 處理完成。\n")

    from core.alignment import run_alignment
    print("\n" + "="*50)
    print("🌐 進入最終階段：跨波段 WCS 全局對齊")
    run_alignment(target)
    
    print("🎉 所有管線任務調度完畢！")

if __name__ == "__main__":
    run_main()