"""
波段處理完之後清掉不再需要的中繼檔。

保留策略的依據是「誰是後續測試的輸入」，不是「哪個階段比較新」：

  01_raw     UNCAL          只有重跑 Stage 1 才需要 → 刪
  02_stage1  rate + amp 切片 1/f 除噪與 Background2D 的測試需要 → 只留樣本
  03_stage2  cal            只有重跑 TweakReg 才需要 → 刪
  04_stage3  tweakreg + 成品 背景匹配 (equalize_backgrounds 直接讀 tweakreg)
                            與疊合重跑都靠它 → 全部保留
  05_deconv  解捲積成品      → 全部保留

之所以能刪 03_stage2，是因為 run_stage_3 看到 04_stage3 已有 _tweakreg.fits
就會跳過 TweakReg；換句話說 cal 檔的用處已經被 tweakreg 檔取代了。

⚠️ 這個模組會真的刪檔案。它只在該波段確實產出成品之後才動手，而且預設是
dry-run，要明確傳 dry_run=False 才會執行。
"""
import shutil
from pathlib import Path

try:
    from config import ROOT_DIR, CLEANUP_KEEP_AMP_SAMPLES
except ImportError:
    ROOT_DIR = Path(".")
    CLEANUP_KEEP_AMP_SAMPLES = 24


def _size(paths) -> int:
    total = 0
    for p in paths:
        try:
            total += p.stat().st_size
        except OSError:
            pass
    return total


def _gib(n: int) -> str:
    return f"{n / 2**30:.2f} GiB"


def cleanup_band(target: str, filt: str, dry_run: bool = True,
                 keep_samples: int = None) -> dict:
    """
    清掉一個波段的中繼檔，回傳統計。dry_run=True 時只列出不刪。

    安全條件：04_stage3 裡必須已經有 *final_i2d.fits，否則整個跳過 —— 沒有成品
    就代表這個波段還沒跑完或失敗了，中繼檔還有用。
    """
    keep_samples = CLEANUP_KEEP_AMP_SAMPLES if keep_samples is None else keep_samples
    base = Path(ROOT_DIR) / target / filt
    s3 = base / "04_stage3"

    products = list(s3.glob("*final_i2d.fits"))
    if not products:
        print(f"    ⏭️ {filt}: 04_stage3 沒有成品，保留全部中繼檔不動。")
        return {"skipped": True}

    tweakreg = list(s3.glob("*_tweakreg.fits"))
    if not tweakreg:
        print(f"    ⏭️ {filt}: 找不到 _tweakreg.fits，保留全部中繼檔"
              f"（背景匹配測試需要它，少了它清掉 03_stage2 就回不去了）。")
        return {"skipped": True}

    victims, kept = [], []

    for name in ("01_raw", "03_stage2"):
        d = base / name
        if d.is_dir():
            victims.extend(p for p in d.rglob("*") if p.is_file())

    s1 = base / "02_stage1"
    if s1.is_dir():
        amps = sorted(s1.glob("*amp*_rate.fits"))
        # 樣本取「等間隔」而不是前 N 個：前 N 個很可能全來自同一次曝光、
        # 同一顆偵測器，對除噪測試沒有代表性。
        if amps and keep_samples > 0:
            step = max(1, len(amps) // keep_samples)
            kept = amps[::step][:keep_samples]
        keep_set = set(kept)
        victims.extend(p for p in s1.rglob("*") if p.is_file() and p not in keep_set)

    freed = _size(victims)
    print(f"    🧹 {filt}: {'將刪除' if dry_run else '刪除'} {len(victims)} 檔"
          f"（{_gib(freed)}），保留 {len(kept)} 個 amp 樣本 + "
          f"{len(tweakreg)} 個 tweakreg + {len(products)} 個成品")

    if not dry_run:
        for p in victims:
            try:
                p.unlink()
            except OSError as exc:
                print(f"       ⚠️ 刪不掉 {p.name}: {exc}")
        for name in ("01_raw", "03_stage2"):
            d = base / name
            if d.is_dir() and not any(d.rglob("*")):
                shutil.rmtree(d, ignore_errors=True)

    return {"skipped": False, "n_deleted": len(victims), "bytes_freed": freed,
            "n_kept_samples": len(kept), "dry_run": dry_run}
