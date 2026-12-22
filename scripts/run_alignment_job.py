"""
跨波段全域對齊 (Stage 5)：把所有波段的成品重投影到共同畫布並存進 05_Aligned/。

輸入波段來自 pipeline_tasks.json 的 enabled 項目，或由命令列明確指定；不再從
磁碟上「剛好存在的目錄」猜測本次資料集範圍。

⚠️ 兩件已知的疑慮 (見 NOTES.md)：
  1. 每個波段在 Stage 3 都已經用 TweakReg 絕對對齊到 GAIADR3，所以第二階
     astroalign 預設停用；--refine 才會啟用，且候選變換必須通過 sanity checks。
  2. 全局畫布取最細的像素尺度 (NIRCam SW 0.031"/px) 且是所有波段的聯集，
     單張 float64 約 2 GiB，本機只有 11 GiB RAM。會吃 swap，會慢。

預設寫進 05_Aligned/。用 --output-dir 指定新目錄可另存一組對齊產品。
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ⚠️ 必須排在所有 core.* 之前：config 會設定 CRDS_PATH / CRDS_SERVER_URL。
import config  # noqa: F401

from core.alignment import run_alignment


def _load_tasks(json_path="pipeline_tasks.json"):
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _parse_args(argv=None):
    ap = argparse.ArgumentParser(description="把指定波段投影到共同 WCS 畫布")
    ap.add_argument("filters", nargs="*", help="明確指定波段；預設使用 enabled=true 項目")
    ap.add_argument("--tasks", default="pipeline_tasks.json", help="任務 JSON 路徑")
    ap.add_argument("--all", action="store_true", help="使用任務檔中的全部波段（包含 disabled）")
    ap.add_argument("--refine", action="store_true", help="實驗性啟用 astroalign 二次精修")
    ap.add_argument("--reference", default=None, help="astroalign 的參考波段")
    ap.add_argument("--output-dir", type=Path, help="另存到尚未建立的輸出目錄")
    ap.add_argument("--allow-stale", action="store_true",
                    help="允許輸出目錄保留本次範圍外的 aligned 舊檔")
    return ap.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    if args.filters and args.all:
        print("❌ 不能同時提供波段清單與 --all。")
        return 1
    if args.reference and not args.refine:
        print("❌ --reference 只有搭配 --refine 才有意義。")
        return 1
    data = _load_tasks(args.tasks)
    if not data or not data.get("target"):
        print(f"❌ {args.tasks} 讀不到 target，無法對齊。")
        return 1
    target = data["target"]
    base = Path(config.ROOT_DIR) / target

    known = {t["filter"]: t for t in data.get("tasks", [])}
    if args.filters:
        filters = args.filters
        unknown = sorted(set(filters) - set(known))
        if unknown:
            print(f"❌ 任務檔找不到指定波段：{', '.join(unknown)}")
            return 1
    elif args.all:
        filters = list(known)
    else:
        filters = [t["filter"] for t in data.get("tasks", []) if t.get("enabled") is True]

    if not filters:
        print("❌ 沒有選到任何波段；請設定 enabled=true 或在命令列指定波段。")
        return 1

    print(f"🎯 目標: {target}")
    print(f"📦 本次明確選取 {len(filters)} 個波段")
    missing = []
    for filt in filters:
        products = sorted((base / filt / "04_stage3").glob("*final_i2d.fits"))
        ok = len(products) == 1
        print(f"   {'✅' if ok else '❌'} {filt} ({len(products)} 個成品)")
        if not ok:
            missing.append(filt)

    if missing:
        print(f"\n⛔ 這 {len(missing)} 個波段不是恰好一個成品，不啟動對齊："
              f"{', '.join(missing)}")
        return 1

    t0 = time.perf_counter()
    try:
        run_alignment(
            target,
            filters=filters,
            refine=args.refine,
            allow_stale=args.allow_stale,
            reference_filter=args.reference,
            output_dir=args.output_dir,
        )
    except Exception as exc:
        print(f"\n❌ 對齊失敗: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        return 1

    print(f"\n🎉 跨波段對齊完成，耗時 {(time.perf_counter() - t0) / 60:.1f} 分")
    output_dir = args.output_dir or base / "05_Aligned"
    print(f"   成品位於 {output_dir}")
    print(f"   本次精確輸入清單已寫入 {output_dir / 'alignment_manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
