import argparse
import dataclasses
import json
import os
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

# ⚠️ config 必須在任何 core.* 之前 import：它會設定 CRDS_PATH / CRDS_SERVER_URL，
# 而 core 底下的模組一 import 就會把 jwst (連帶 crds) 拉進來，crds 是在 import
# 當下就讀走環境變數的，順序顛倒的話設定不會生效。
import config
from core.alignment import write_json
from core.cleanup import cleanup_band
from core.deconv import make_theoretical_psf, run_deconv
from core.destripe_selfblur import run_selfblur_refine
from core.downloader import download_uncal_data
from core.mosaic import run_stage_3
from core.pipeline12 import run_stages_1_and_2
from core.selection import for_target

# 波段失敗後等多久再試，給遠端服務時間恢復。
RETRY_WAIT_SEC = 300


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
    run_deconv(image, out_dir=out_dir, num_iter=config.DECONV_ITERATIONS, psf_path=psf_path)


def load_tasks(json_path="pipeline_tasks.json"):
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"❌ 找不到 {json_path}！請先執行 `python -m core scout --target 你的天體`")
        return None
    except (OSError, json.JSONDecodeError) as exc:
        print(f"❌ 無法讀取任務檔 {json_path}: {type(exc).__name__}: {exc}")
        return None


def _stage3_products(target, filt):
    return sorted((Path(config.ROOT_DIR) / target / filt / "04_stage3").glob("*final_i2d.fits"))


def _jsonable_config():
    snapshot = {}
    for name in dir(config):
        if not name.isupper():
            continue
        value = getattr(config, name)
        if isinstance(value, Path):
            snapshot[name] = str(value)
        elif isinstance(value, tuple):
            snapshot[name] = list(value)
        elif isinstance(value, (str, int, float, bool, list, dict)) or value is None:
            snapshot[name] = value
    return snapshot


def _start_run_manifest(target, tasks_path, active_tasks, options, rules):
    manifest_dir = Path(config.ROOT_DIR) / target / "_run_manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    path = manifest_dir / f"run_{now.strftime('%Y%m%dT%H%M%SZ')}_{os.getpid()}.json"
    payload = {
        "schema_version": 1,
        "status": "running",
        "started_utc": now.isoformat(),
        "target": target,
        "task_source": str(Path(tasks_path).resolve()),
        "selected_tasks": active_tasks,
        "options": options,
        "config": _jsonable_config(),
        "selection": dataclasses.asdict(rules),
        "band_status": {},
    }
    write_json(path, payload)
    return path, payload


def _process_band(target, task, search, rules, resume_postprocess):
    """跑完一個波段，回傳寫進執行快照的 (狀態, 說明)。"""
    filt = task["filter"]
    post_warnings = []
    started = time.perf_counter()

    existing_products = _stage3_products(target, filt)
    if len(existing_products) > 1:
        print(
            f"⛔ {filt} 找到 {len(existing_products)} 個 Stage 3 成品，"
            "無法安全判定該用哪一個，跳過。\n"
        )
        return "blocked", f"found {len(existing_products)} Stage 3 products"
    if existing_products and not resume_postprocess:
        print(f"⏭️ {filt} 已有 Stage 3 成品，整個波段跳過；不會重複套用 self-blur 或覆寫後處理。\n")
        return "skipped_existing", None

    if existing_products:
        print(f"🔁 {filt} 依 --resume-postprocess 跳過下載與 Stage 1–3，從既有成品接續後處理。")
    else:
        # 步驟 A: 強韌下載 (自帶斷點續傳與重試)
        uncal_files = download_uncal_data(target, task, search, rules)

        if not uncal_files:
            print("⏭️ 缺少檔案，跳過此任務。\n")
            return "no_input_data", None

        # 步驟 B: Stage 1 & 2 (包含高階 Background2D 1/f 去雜訊)
        result = run_stages_1_and_2(target, task, uncal_files)
        if isinstance(result, tuple) and result[0] == 0:
            print(f"⛔ {filt} 的 Stage 1&2 全部失敗（{result[1]} 個檔案），跳過後續步驟。\n")
            return "stage12_failed", f"{result[1]} files failed"

        # 步驟 C: 客製化 Stage 3 (TweakReg 寬容對齊 + 中位數畫布疊合)
        run_stage_3(target, task, rules)
        if not _stage3_products(target, filt):
            print(f"⛔ {filt} 沒有產生 Stage 3 成品，跳過後處理。\n")
            return "stage3_missing_product", None

    # 步驟 C.5: Stage 3.5 self-blur 去條紋 (標準 1/f 堆疊的第三層；
    # SIRS 在 Detector1 顧源頭，這裡收成品前的高頻殘留)。刻意放在解捲積
    # 之前 —— 解捲積吃的是這一步更新後的成品。詳見 core/destripe_selfblur.py。
    if config.SELFBLUR_ENABLED:
        try:
            run_selfblur_refine(target, task, rules)
        except Exception as exc:
            print(
                f"    ⚠️ {filt} self-blur 失敗，保留未去條紋的成品繼續: {type(exc).__name__}: {exc}"
            )
            post_warnings.append(f"selfblur: {type(exc).__name__}: {exc}")

    # 步驟 D: 解捲積 (理論 PSF)
    # 刻意放在 Stage 3 之後、跨波段對齊之前：對齊會重投影並內插，先解捲積
    # 才是在原生取樣上做，核心與資料的對應最單純。
    if config.DECONV_ENABLED:
        try:
            deconvolve_band(target, task)
        except Exception as exc:
            # 解捲積失敗不該讓整條管線停下 —— Stage 3 的成品已經產出了，
            # 它才是後續所有步驟真正依賴的東西。
            print(f"    ⚠️ {filt} 解捲積失敗，保留疊合成品繼續: {type(exc).__name__}: {exc}")
            post_warnings.append(f"deconv: {type(exc).__name__}: {exc}")

    # 步驟 E: 清掉不再需要的中繼檔 (刻意排在解捲積之後，確定成品都產出了)
    if config.CLEANUP_AFTER_BAND:
        try:
            cleanup_band(target, filt, dry_run=config.CLEANUP_DRY_RUN)
        except Exception as exc:
            print(f"    ⚠️ {filt} 清理失敗，中繼檔原樣保留: {type(exc).__name__}: {exc}")
            post_warnings.append(f"cleanup: {type(exc).__name__}: {exc}")

    print(f"✅ 波段 {filt} 處理完成，耗時 {(time.perf_counter() - started) / 60:.1f} 分。")
    if post_warnings:
        return "complete_with_warnings", "; ".join(post_warnings)
    return "complete", None


def run_main(
    tasks_path="pipeline_tasks.json",
    filters=None,
    align=False,
    resume_postprocess=False,
    refine_alignment=False,
    allow_stale_aligned=False,
    alignment_output_dir=None,
    attempts=1,
):
    print("🚀 啟動 JWST 企業級管線...")
    if alignment_output_dir is not None:
        if not align:
            print("❌ --alignment-output-dir 必須搭配 --align。")
            return 2
        alignment_output_dir = Path(alignment_output_dir).absolute()
        if alignment_output_dir.exists() or alignment_output_dir.is_symlink():
            print(f"❌ 跨波段輸出目錄已存在：{alignment_output_dir}")
            return 2

    # 1. 讀取作戰清單
    data = load_tasks(tasks_path)
    if not data:
        return 2

    target = data.get("target")
    tasks = data.get("tasks", [])
    if not target or not isinstance(tasks, list):
        print("❌ 任務檔必須包含非空 target 與 tasks 陣列。")
        return 2
    # scout 階段實際用來查詢的座標/半徑。若 pipeline_tasks.json 是舊格式 (沒有這些
    # 欄位)，search 設為 None，讓 downloader 退回自行解析 target 名稱的舊行為；
    # 新格式底下 ra/dec 為 None 則代表當初是純 proposal_id 查詢，不加座標條件。
    search = (
        {
            "ra": data.get("ra"),
            "dec": data.get("dec"),
            "search_radius_arcmin": data.get("search_radius_arcmin"),
        }
        if "ra" in data
        else None
    )

    # 命令列明確指定波段時，以命令列為準；否則才採用 manifest 的 enabled。
    if filters:
        wanted = set(filters)
        active_tasks = [t for t in tasks if t.get("filter") in wanted]
        missing = wanted - {t.get("filter") for t in active_tasks}
        if missing:
            print(f"❌ 任務檔找不到指定波段：{', '.join(sorted(missing))}")
            return 2
    else:
        active_tasks = [t for t in tasks if t.get("enabled") is True]

    active_filters = [t.get("filter") for t in active_tasks]
    duplicates = sorted({f for f in active_filters if active_filters.count(f) > 1})
    if duplicates:
        print(f"❌ 任務檔包含重複波段：{', '.join(duplicates)}")
        return 2

    if not active_tasks:
        print("💨 所有任務皆為 disabled，無需執行。")
        return 0

    rules = for_target(target)
    manifest_path, run_manifest = _start_run_manifest(
        target,
        tasks_path,
        active_tasks,
        {
            "align": bool(align),
            "resume_postprocess": bool(resume_postprocess),
            "refine_alignment": bool(refine_alignment),
            "allow_stale_aligned": bool(allow_stale_aligned),
            "alignment_output_dir": (
                str(alignment_output_dir) if alignment_output_dir is not None else None
            ),
            "attempts": attempts,
        },
        rules,
    )

    def record_band(filt, status, detail=None):
        run_manifest["band_status"][filt] = {"status": status}
        if detail:
            run_manifest["band_status"][filt]["detail"] = detail
        write_json(manifest_path, run_manifest)

    print(f"🎯 目標天體: {target}")
    print(f"🧹 挑檔規則: {rules}")
    print(f"📋 共攔截到 {len(tasks)} 筆任務，其中 {len(active_tasks)} 筆已啟用等待執行。\n")
    print("=" * 50)

    # 2. 依照任務清單調度各個模組
    failed = []
    for idx, task in enumerate(active_tasks):
        filt = task["filter"]
        print(
            f"▶️ [任務 {idx + 1}/{len(active_tasks)}] 開始處理 {filt} "
            f"({task['instrument']} / Prop: {task['proposal_id']})"
        )
        for attempt in range(1, attempts + 1):
            try:
                status, detail = _process_band(target, task, search, rules, resume_postprocess)
                break
            except Exception as exc:
                # TweakReg 用的 GAIA 星表服務會間歇性回傳錯誤頁，隔一段時間就會自己好。
                # 已完成的 Stage 1&2 檔案會自動跳過，重試很便宜。
                if attempts == 1:
                    raise
                traceback.print_exc()
                status, detail = "failed", f"{type(exc).__name__}: {exc}"
                print(f"⚠️ {filt} 第 {attempt}/{attempts} 次失敗: {detail}")
                if attempt < attempts:
                    print(f"   等待 {RETRY_WAIT_SEC} 秒後重試...")
                    time.sleep(RETRY_WAIT_SEC)
        if status == "failed":
            failed.append(filt)
        record_band(filt, status, detail)
        print()

    if align:
        from core.alignment import run_alignment

        print("\n" + "=" * 50)
        print("🌐 依 --align 進入跨波段 WCS 全局對齊")
        run_alignment(
            target,
            filters=[t["filter"] for t in active_tasks],
            refine=refine_alignment,
            allow_stale=allow_stale_aligned,
            output_dir=alignment_output_dir,
        )
    else:
        print(
            "\n⏸️ 未指定 --align；不自動覆寫跨波段成品。"
            "確認本次波段範圍後再執行 python -m core align。"
        )

    run_manifest["status"] = "complete_with_failures" if failed else "complete"
    run_manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(manifest_path, run_manifest)
    print(f"🧾 本次執行快照: {manifest_path}")
    if failed:
        print(f"❌ 這些波段最終失敗：{', '.join(failed)}")
        return 1
    print("🎉 所有管線任務調度完畢！")
    return 0


def _parse_args():
    ap = argparse.ArgumentParser(description="JWST 多波段處理管線")
    ap.add_argument("--tasks", default="pipeline_tasks.json", help="任務 JSON 路徑")
    ap.add_argument(
        "--filters",
        nargs="+",
        default=None,
        help="明確指定波段；未提供時只跑任務檔中 enabled=true 的項目",
    )
    ap.add_argument(
        "--resume-postprocess",
        action="store_true",
        help="對已有 Stage 3 成品的波段明確接續 self-blur/deconv/cleanup",
    )
    ap.add_argument(
        "--align", action="store_true", help="完成後對本次選取的波段做全局 WCS 投影；預設不自動執行"
    )
    ap.add_argument(
        "--refine-alignment",
        action="store_true",
        help="實驗性啟用 astroalign 二次精修；預設只做 WCS 投影",
    )
    ap.add_argument(
        "--allow-stale-aligned",
        action="store_true",
        help="允許 05_Aligned 留著本次範圍外的舊波段（不建議）",
    )
    ap.add_argument(
        "--alignment-output-dir", type=Path, help="搭配 --align，將跨波段產品寫到尚未建立的目錄"
    )
    ap.add_argument(
        "--attempts",
        type=int,
        default=1,
        help="每個波段最多嘗試幾次。大於 1 時，失敗的波段會重試，"
        "仍失敗就記錄下來並繼續下一個；預設遇到錯誤就停止",
    )
    args = ap.parse_args()
    if args.attempts < 1:
        ap.error("--attempts 至少是 1")
    return args


if __name__ == "__main__":
    args = _parse_args()
    raise SystemExit(
        run_main(
            tasks_path=args.tasks,
            filters=args.filters,
            align=args.align,
            resume_postprocess=args.resume_postprocess,
            refine_alignment=args.refine_alignment,
            allow_stale_aligned=args.allow_stale_aligned,
            alignment_output_dir=args.alignment_output_dir,
            attempts=args.attempts,
        )
    )
