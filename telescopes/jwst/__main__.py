"""JWST 的下載、校正、疊合與單步工具。單一目標的配方用 python -m targets。

  python -m telescopes.jwst scout --target "NGC 5134"              查 MAST，寫出任務檔
  python -m telescopes.jwst run --attempts 3                       依任務檔從下載做到疊合
  python -m telescopes.jwst align L483 --bands F115W F200W         把波段投影到共同畫布
  python -m telescopes.jwst pca L483 -n 3 -o pca-trial             主成分
  python -m telescopes.jwst nmf L483 --recipe recipe.json          盲解混
  python -m telescopes.jwst deconv image.fits -n 3                 Richardson-Lucy 解捲積
  python -m telescopes.jwst compare-background DIR -o report.json  比較背景配對的統計量

TARGET 是 ROOT_DIR 底下的資料夾名稱。-i 與 -o 可以是絕對路徑，或相對於該資料夾。
"""

import argparse
import json
import sys
from pathlib import Path

import config
from telescopes.jwst import settings


def _scout(args):
    from telescopes.jwst.scout import scout

    if not args.target and not args.proposal:
        raise SystemExit("請至少提供 --target 或 --proposal。")
    return 0 if scout(args.target, args.proposal, args.radius, args.output) else 1


def _run(args):
    from telescopes.jwst.run import run_main

    if args.attempts < 1:
        raise SystemExit("--attempts 至少是 1")
    return run_main(
        tasks_path=args.tasks,
        filters=args.filters,
        align=args.align,
        resume_postprocess=args.resume_postprocess,
        refine_alignment=args.refine_alignment,
        allow_stale_aligned=args.allow_stale_aligned,
        alignment_output_dir=args.alignment_output_dir,
        attempts=args.attempts,
    )


def _align(args):
    from telescopes.jwst.alignment import run_alignment

    if args.reference and not args.refine:
        raise SystemExit("--reference 只有搭配 --refine 才有意義。")
    if args.tasks:
        data = json.loads(args.tasks.read_text(encoding="utf-8"))
        if data["target"] != args.target:
            raise SystemExit(f"{args.tasks} 是 {data['target']} 的任務檔，不是 {args.target}。")
        bands = [t["filter"] for t in data["tasks"] if t.get("enabled") is True]
    else:
        bands = args.bands
    base = Path(config.ROOT_DIR) / args.target
    counts = {b: len(list((base / b / "04_stage3").glob("*final_i2d.fits"))) for b in bands}
    wrong = [f"{b} ({n} 個)" for b, n in counts.items() if n != 1]
    if wrong or not bands:
        raise SystemExit(f"每個波段要恰好一個 Stage 3 成品：{', '.join(wrong) or '沒有選到波段'}")
    run_alignment(
        args.target,
        filters=bands,
        refine=args.refine,
        allow_stale=args.allow_stale,
        reference_filter=args.reference,
        output_dir=base / args.output if args.output else None,
    )
    return 0


def _exclude(names):
    """MIRI 代表所有 MIRI 濾鏡。"""
    from telescopes.jwst.nmf import FILTER_WAVELENGTHS_UM

    miri = [band for band, wave in FILTER_WAVELENGTHS_UM.items() if wave > 5]
    return [b for name in names or [] for b in (miri if name.upper() == "MIRI" else [name])]


def _pca(args):
    from telescopes.jwst.pca import run_pca

    run_pca(
        args.target,
        n_components=args.components,
        input_dir=args.input,
        pattern=args.pattern,
        out_dir=args.output,
        normalize=args.normalize,
        norm_pct=args.norm_pct,
        out_range=tuple(args.range),
        nan_fill=args.nan_fill,
        bands=args.bands,
        exclude=_exclude(args.exclude),
        mask_pattern=args.mask_from,
        project_with=args.project_with,
        center=not args.additive,
    )
    return 0


def _nmf(args):
    from telescopes.jwst.nmf import run_nmf

    run_nmf(
        args.target,
        recipe=json.loads(args.recipe.read_text(encoding="utf-8")) if args.recipe else None,
        input_dir=args.input,
        pattern=args.pattern,
        out_dir=args.output,
        bands=args.bands,
        exclude=_exclude(args.exclude),
        mask_pattern=args.mask_from,
        project_with=args.project_with,
        n_sub=args.n_sub,
        smooth_weight=args.smooth_weight,
        anchor_weight=args.anchor_weight,
        rel_floor=args.rel_floor,
        fit_iters=args.fit_iters,
        project_iters=args.project_iters,
        seed=args.seed,
        fit_only=args.fit_only,
        standardize_bands=args.standardize_bands,
    )
    return 0


def _deconv(args):
    from telescopes.jwst.deconv import run_deconv

    run_deconv(
        args.image,
        out_dir=args.output,
        num_iter=args.iterations,
        size=args.size,
        fwhm=args.fwhm,
        nsigma=args.nsigma,
        max_stars=args.max_stars,
        tile=args.tile,
        psf_path=args.psf,
    )
    return 0


def _compare_background(args):
    from telescopes.jwst.background_check import compare

    compare(args.stage3, args.output, args.limit, args.neighbors)
    return 0


def _layer_options(command):
    """pca 與 nmf 共用的輸入輸出選項。"""
    add = command.add_argument
    add("target", help="ROOT_DIR 底下的目標資料夾")
    add("-i", "--input", help="輸入資料夾，預設 05_Aligned")
    add("-p", "--pattern", default="*.fits", help="搭配 -i 的檔名樣式")
    add("-o", "--output", help="輸出資料夾")
    add("--bands", nargs="+", help="只用這些波段")
    add("--exclude", nargs="+", help="排除這些波段，寫 MIRI 代表所有 MIRI 濾鏡")
    add("--mask-from", help="改用這組檔案決定哪些像素有效，例如去星圖要用原始檔")
    add("--project-with", help="沿用既有基底只做投影，給資料夾或 .npz")


def parser():
    ap = argparse.ArgumentParser(
        prog="python -m telescopes.jwst",
        description=__doc__,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    commands = ap.add_subparsers(dest="command", required=True)

    def command(name, run, text):
        made = commands.add_parser(name, help=text, description=text)
        made.set_defaults(run=run)
        return made

    add = command("scout", _scout, "查 MAST 並寫出任務檔").add_argument
    add("--target", help="天體名稱，用來解析座標")
    add("--proposal", help="計畫編號，單獨使用時不解析名稱")
    add(
        "--radius",
        type=float,
        default=settings.DEFAULT_SEARCH_RADIUS_ARCMIN,
        help="搜尋半徑 (角分)",
    )
    add("-o", "--output", default="pipeline_tasks.json", help="任務檔，已存在時會覆寫")

    add = command("run", _run, "依任務檔下載、校正並疊合每個波段").add_argument
    add("--tasks", default="pipeline_tasks.json", help="任務 JSON 路徑")
    add("--filters", nargs="+", help="明確指定波段，未提供時只跑任務檔中 enabled=true 的項目")
    add(
        "--resume-postprocess",
        action="store_true",
        help="對已有 Stage 3 成品的波段明確接續 self-blur/deconv/cleanup",
    )
    add("--align", action="store_true", help="完成後對本次選取的波段做全局 WCS 投影")
    add(
        "--refine-alignment",
        action="store_true",
        help="實驗性啟用 astroalign 二次精修，預設只做 WCS 投影",
    )
    add(
        "--allow-stale-aligned",
        action="store_true",
        help="允許 05_Aligned 留著本次範圍外的舊波段（不建議）",
    )
    add("--alignment-output-dir", type=Path, help="搭配 --align，寫到尚未建立的目錄")
    add(
        "--attempts",
        type=int,
        default=1,
        help="每個波段最多嘗試幾次。大於 1 時，仍失敗就記錄下來並繼續下一個，預設遇到錯誤就停止",
    )

    made = command("align", _align, "把各波段成品投影到共同畫布")
    add = made.add_argument
    add("target", help="ROOT_DIR 底下的目標資料夾")
    which = made.add_mutually_exclusive_group(required=True)
    which.add_argument("--bands", nargs="+", help="要對齊的波段")
    which.add_argument("--tasks", type=Path, help="改用任務檔裡 enabled 的波段")
    add("-o", "--output", type=Path, help="尚未建立的輸出資料夾，預設 05_Aligned")
    add("--refine", action="store_true", help="實驗性啟用 astroalign 二次精修")
    add("--reference", help="astroalign 的參考波段")
    add("--allow-stale", action="store_true", help="允許輸出資料夾保留範圍外的舊檔")

    made = command("pca", _pca, "把多個波段濃縮成主成分")
    _layer_options(made)
    add = made.add_argument
    add("-n", "--components", type=int, default=3, help="主成分數量")
    add("--normalize", choices=["none", "percentile", "minmax"], default="none")
    add("--norm-pct", type=float, default=0.1, help="percentile 模式每端截掉的百分比")
    add("--range", type=float, nargs=2, default=(0.0, 1.0), metavar=("LO", "HI"))
    add("--nan-fill", type=float, help="把無資料的 NaN 換成這個值")
    add("--additive", action="store_true", help="輸入是可加圖層 (星點層)，投影時不減平均")

    made = command("nmf", _nmf, "盲解混，成分已知的目標請改用 Toolkit/unmix.py")
    _layer_options(made)
    add = made.add_argument
    add("--recipe", type=Path, help="成分配方 JSON，格式見 telescopes/jwst/nmf.py")
    add("-n", "--n-sub", type=int, default=300_000, help="訓練用的抽樣像素數")
    add("--smooth-weight", type=float, default=1.0)
    add("--anchor-weight", type=float, default=1.0)
    add("--rel-floor", type=float, default=0.08, help="逐像素相對誤差下限")
    add("--fit-iters", type=int, default=400)
    add("--project-iters", type=int, default=150)
    add("--seed", type=int, default=0)
    add("--fit-only", action="store_true", help="只訓練並報告基底")
    add("--standardize-bands", action="store_true", help="以各波段第 90 百分位縮放後再擬合")

    add = command("deconv", _deconv, "對一張疊合成品做解捲積").add_argument
    add("image", help="輸入 FITS")
    add("-n", "--iterations", type=int, default=15, help="越多越銳利，也越放大雜訊")
    add("-o", "--output", help="輸出資料夾，預設是輸入檔旁邊的 07_Deconv")
    add("--psf", help="外部 PSF，例如 Toolkit/stpsf_models.py stamp 的輸出，不給就從星點量")
    add("--size", type=int, default=31, help="PSF 邊長 (像素)")
    add("--fwhm", type=float, default=3.0, help="偵星用的 FWHM 初值 (像素)")
    add("--nsigma", type=float, default=20.0, help="偵星門檻")
    add("--max-stars", type=int, default=200, help="最多用幾顆星建 PSF")
    add("--tile", type=int, default=1024, help="分塊邊長")

    add = command("compare-background", _compare_background, "比較背景配對的統計量").add_argument
    add("stage3", type=Path, help="放 *_tweakreg.fits 的資料夾")
    add("-o", "--output", type=Path, required=True, help="新的 JSON 報告")
    add("--limit", type=int, default=48, help="只取相鄰的這麼多張，0 代表全部")
    add("-k", "--neighbors", type=int, default=10)
    return ap


def main(argv=None):
    args = parser().parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
