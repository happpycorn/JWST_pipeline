"""
重跑 5 個 MIRI 波段的 Stage 3，套用 N159S 排除清單。

背景：MIRI 那批是 2026-08-13 跑的，比 config.TARGET_NAME_EXCLUDE_SUBSTRINGS
這個設定還早，所以當時沒有任何排除。實測每個 MIRI 波段的 cal 檔裡有 8 張是
LHA-120-N-159S-MIRI (約佔三分之一)，被一起疊進同一張畫布，導致 MIRI 的成品
涵蓋的天區跟 NIRCam 那批對不起來 (中心差約 2 角分、RA 方向的範圍也不同)。

這支腳本會先把舊的成品與舊的 _tweakreg.fits 搬到備份目錄 (不是刪除)，讓
run_stage_3 重新對「只含 N159 主體」的那 16-17 張跑 TweakReg 與疊合。
"""
import glob
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ⚠️ 必須排在所有 core.* 之前：config 會設定 CRDS_PATH / CRDS_SERVER_URL。
import config  # noqa: F401

from core.mosaic import run_stage_3

TARGET = "Proposal 5114"
MIRI_FILTERS = ["F770W", "F1000W", "F1280W", "F1500W", "F2100W"]
BACKUP_DIRNAME = os.environ.get("MIRI_BACKUP_DIR", "_pre_159S_exclusion")


def archive_previous(base_dir: Path) -> int:
    """
    把上一輪 (未套用排除清單) 的成品與 TweakReg 結果搬進備份目錄。

    刻意用搬的而不是刪的：萬一之後想比對「有沒有含 N159S」的差別，或這次重跑
    出了問題，舊結果都還在。run_stage_3 看到成品不存在才會真的重跑。
    """
    s3_dir = base_dir / "04_stage3"
    backup = s3_dir / BACKUP_DIRNAME
    moved = 0
    targets = glob.glob(str(s3_dir / "*final_i2d.fits")) + glob.glob(str(s3_dir / "*_tweakreg.fits"))
    if not targets:
        return 0
    backup.mkdir(parents=True, exist_ok=True)
    for p in targets:
        shutil.move(p, backup / Path(p).name)
        moved += 1
    return moved


def main():
    print(f"🎯 目標: {TARGET}")
    print(f"📋 重跑 {len(MIRI_FILTERS)} 個 MIRI 波段的 Stage 3 (套用 N159S 排除清單)")
    print("=" * 60)

    band_times, failed = {}, {}
    t_all = time.perf_counter()

    for idx, filt in enumerate(MIRI_FILTERS):
        base_dir = Path(config.ROOT_DIR) / TARGET / filt
        if not base_dir.exists():
            print(f"⏭️ 找不到 {base_dir}，跳過 {filt}。")
            continue

        print(f"\n▶️ [{idx + 1}/{len(MIRI_FILTERS)}] {filt}")
        moved = archive_previous(base_dir)
        print(f"    📦 已把 {moved} 個舊檔搬到 04_stage3/{BACKUP_DIRNAME}/")

        t0 = time.perf_counter()
        try:
            run_stage_3(TARGET, {"filter": filt})
            dt = time.perf_counter() - t0
            band_times[filt] = dt
            print(f"✅ {filt} 完成 — {dt / 60:.1f} 分")
        except Exception as exc:
            print(f"❌ {filt} 失敗: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            failed[filt] = f"{type(exc).__name__}: {exc}"

    print("\n" + "=" * 60)
    for filt, dt in band_times.items():
        print(f"{filt:<10}{dt / 60:>8.1f} 分")
    if failed:
        print(f"\n❌ 失敗 {len(failed)} 個：")
        for filt, err in failed.items():
            print(f"   {filt}: {err}")
    print(f"\n🎉 MIRI 重跑完成，總耗時 {(time.perf_counter() - t_all) / 60:.1f} 分 "
          f"(成功 {len(band_times)} / 失敗 {len(failed)})")


if __name__ == "__main__":
    main()
