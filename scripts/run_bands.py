"""
跑指定波段的完整流程 (下載 → Stage 1&2 → Stage 3)。

沿用 pipeline_tasks.json 裡的 target 與搜尋條件，確保下載階段的查詢跟 scout
階段完全一致；只是把要處理的 task 限縮成命令列指定的那幾個波段。

用法:
    python run_bands.py                 # 預設跑 NIRCam 長波長那 5 個
    python run_bands.py F140M           # 只跑 F140M
    python run_bands.py F140M F187N     # 跑指定的多個

長波長的像素尺度是 0.063"/px、短波長是 0.031"，同一塊天區的畫布像素數差約
4 倍，所以短波長波段的 Stage 3 明顯比長波長貴 (實測 F115W 約 9.5 小時)。
"""
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ⚠️ 必須排在所有 core.* 之前：config 會設定 CRDS_PATH / CRDS_SERVER_URL，
# 而 crds 是在 import 當下就讀走環境變數的。詳見 config.py 裡的說明。
import config  # noqa: F401

from core.downloader import download_uncal_data
from core.pipeline12 import run_stages_1_and_2
from core.mosaic import run_stage_3

DEFAULT_FILTERS = ["F300M", "F335M", "F360M", "F460M", "F444W;F470N"]

# 單一波段最多嘗試幾次，以及失敗後等多久再重試 (給遠端服務時間恢復)。
MAX_BAND_ATTEMPTS = 3
RETRY_WAIT_SEC = 300


def main():
    data = json.load(open("pipeline_tasks.json", encoding="utf-8"))
    target = data["target"]
    search = {
        "ra": data.get("ra"),
        "dec": data.get("dec"),
        "search_radius_arcmin": data.get("search_radius_arcmin"),
    } if "ra" in data else None

    wanted = sys.argv[1:] or DEFAULT_FILTERS
    tasks = [t for t in data["tasks"] if t["filter"] in wanted]
    missing = set(wanted) - {t["filter"] for t in tasks}
    if missing:
        print(f"⚠️ pipeline_tasks.json 裡找不到這些波段，將略過: {sorted(missing)}")

    print(f"🎯 目標: {target}")
    print(f"📋 本次處理 {len(tasks)} 個波段: {[t['filter'] for t in tasks]}")
    print("=" * 60)

    band_times = {}
    failed = {}
    t_all = time.perf_counter()

    for idx, task in enumerate(tasks):
        filt = task["filter"]
        for attempt in range(1, MAX_BAND_ATTEMPTS + 1):
            suffix = "" if attempt == 1 else f" (第 {attempt} 次嘗試)"
            print(f"\n▶️ [{idx + 1}/{len(tasks)}] 開始處理 {filt} ({task['instrument']}){suffix}")
            t0 = time.perf_counter()
            try:
                uncal_files = download_uncal_data(target, task, search)
                if not uncal_files:
                    print(f"⏭️ {filt} 缺少檔案，跳過。")
                    break
                t_dl = time.perf_counter()

                run_stages_1_and_2(target, task, uncal_files)
                t_s12 = time.perf_counter()

                run_stage_3(target, task)
                t_s3 = time.perf_counter()

                band_times[filt] = (t_dl - t0, t_s12 - t_dl, t_s3 - t_s12, t_s3 - t0)
                print(f"✅ {filt} 完成 — 下載 {t_dl - t0:.0f}s / Stage1&2 {t_s12 - t_dl:.0f}s / "
                      f"Stage3 {t_s3 - t_s12:.0f}s / 小計 {(t_s3 - t0) / 60:.1f} 分")
                break

            except Exception as exc:
                # 🌟 一個波段掛掉不該拖垮整批。實測過 TweakReg 會去打 gsss.stsci.edu
                # 的 GAIA 星表 VO 服務，那個服務會間歇性回傳 HTML 錯誤頁而不是 CSV，
                # 讓 astropy 丟出看起來像格式問題的 InconsistentTableError。這種暫時
                # 性故障隔一段時間就會自己好，所以先重試；真的救不回來就跳過這個波段
                # 繼續跑下一個，最後再一起回報，不要讓五個波段的長時間排程在第二個
                # 就整批中止。
                print(f"⚠️ {filt} 第 {attempt}/{MAX_BAND_ATTEMPTS} 次失敗: "
                      f"{type(exc).__name__}: {exc}")
                traceback.print_exc()
                if attempt < MAX_BAND_ATTEMPTS:
                    print(f"   等待 {RETRY_WAIT_SEC} 秒後重試 "
                          f"(Stage 1&2 已完成的檔案會自動跳過，重試很便宜)...")
                    time.sleep(RETRY_WAIT_SEC)
                else:
                    print(f"❌ {filt} 連續 {MAX_BAND_ATTEMPTS} 次失敗，跳過此波段，繼續下一個。")
                    failed[filt] = f"{type(exc).__name__}: {exc}"

    print("\n" + "=" * 60)
    print("⏱️  各波段耗時分解 (分鐘)")
    print(f"{'波段':<14}{'下載':>8}{'Stage1&2':>10}{'Stage3':>9}{'小計':>9}")
    for filt, (dl, s12, s3, tot) in band_times.items():
        print(f"{filt:<14}{dl / 60:>8.1f}{s12 / 60:>10.1f}{s3 / 60:>9.1f}{tot / 60:>9.1f}")

    if failed:
        print(f"\n❌ 有 {len(failed)} 個波段最終失敗：")
        for filt, err in failed.items():
            print(f"   {filt}: {err}")

    print(f"\n🎉 全部完成，總耗時 {(time.perf_counter() - t_all) / 3600:.2f} 小時 "
          f"(成功 {len(band_times)} / 失敗 {len(failed)})")


if __name__ == "__main__":
    main()
