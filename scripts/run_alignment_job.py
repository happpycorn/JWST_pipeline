"""
跨波段全域對齊 (Stage 5)：把所有波段的成品重投影到共同畫布並存進 05_Aligned/。

這支腳本刻意做成獨立的驅動程式而不是接在 run_bands.py 裡，因為 run_alignment
從來沒有在這批資料上跑過，需要能單獨重跑、單獨看日誌。

⚠️ 兩件已知的疑慮 (見 NOTES.md)：
  1. 每個波段在 Stage 3 都已經用 TweakReg 絕對對齊到 GAIADR3，所以第二階的
     astroalign 特徵匹配位移「理論上應該接近零」。跑完務必檢查實際位移量。
  2. 全局畫布取最細的像素尺度 (NIRCam SW 0.031"/px) 且是所有波段的聯集，
     單張 float64 約 2 GiB，本機只有 11 GiB RAM。會吃 swap，會慢。

輸出不會覆蓋 04_stage3/*_final_i2d.fits，只寫進 05_Aligned/。
"""
import glob
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ⚠️ 必須排在所有 core.* 之前：config 會設定 CRDS_PATH / CRDS_SERVER_URL。
import config  # noqa: F401

from core.alignment import run_alignment


def _load_target(json_path="pipeline_tasks.json"):
    """目標從 pipeline_tasks.json 動態讀取，不寫死 —— 寫死會隨換目標過期。"""
    import json
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f).get("target")
    except Exception:
        return None


def main():
    TARGET = _load_target()
    if not TARGET:
        print("❌ pipeline_tasks.json 讀不到 target，無法對齊。")
        return 1
    base = Path(config.ROOT_DIR) / TARGET

    # 刻意不寫死波段數量：改成「凡是有 04_stage3 目錄的波段，就該有成品」。
    # 寫死的常數會過期 —— 第一版寫成 16，但實際只有 15 個波段
    # (F444W;F470N 是雙濾鏡同一次觀測、只產生一個成品)，差點讓對齊拒絕啟動。
    band_dirs = sorted(p.parent for p in base.glob("*/04_stage3"))
    products = {p.parent.parent.name: p
                for p in base.glob("*/04_stage3/*final_i2d.fits")}

    print(f"🎯 目標: {TARGET}")
    print(f"📦 {len(band_dirs)} 個波段目錄，其中 {len(products)} 個有成品")

    missing = [d.name for d in band_dirs if d.name not in products]
    for d in band_dirs:
        print(f"   {'✅' if d.name in products else '❌'} {d.name}")

    if missing:
        print(f"\n⛔ 這 {len(missing)} 個波段沒有成品，不啟動對齊：{', '.join(missing)}")
        print("   對齊會用第一個波段當基準星圖並把所有波段投到同一張畫布，"
              "缺波段跑出來的結果之後還是得整批重跑，不如現在就停。")
        return 1

    t0 = time.perf_counter()
    try:
        run_alignment(TARGET)
    except Exception as exc:
        print(f"\n❌ 對齊失敗: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        return 1

    print(f"\n🎉 跨波段對齊完成，耗時 {(time.perf_counter() - t0) / 60:.1f} 分")
    print(f"   成品位於 {base / '05_Aligned'}")
    print("\n⚠️ 下一步請人工確認：日誌裡第二階算出來的位移量是多少？"
          " 接近零 → 該步可跳過；不接近零 → 先查清楚是 TweakReg 殘差還是特徵配錯。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
