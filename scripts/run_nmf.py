"""
Stage 6alt 驅動腳本：對多波段成品做非負光譜解混。

L483 的正式模型是固定五成分「RGB 連續譜＋Paα/H2 窄波」；Proposal 5114/N159
的正式模型是固定六成分「RGB 連續譜＋F212N/F335M/F470N excess」。這避免舊版
四成分 blind NMF 把空間變化的 continuum 塞進掛著物種名稱的成分。其他 target
維持原本的 Spectral-Smooth blind NMF；舊實驗可明確指定 ``--model blind``。

recipe (種子/平滑配方) 是綁定特定波段組合寫死的，見 core/nmf.py 的 RECIPES
登記表——目前內建 L483 (F115W/F187N/F200W/F335M/F444W/F470N) 與 Proposal 5114
(NIRCam：F115W/F140M/F210M/F212N/F300M/F335M/F360M/F460M/F470N) 兩份。沒指定
recipe 時會用 target 名稱去 RECIPES 挑，挑不到才退回 L483 的 DEFAULT_RECIPE。
換一批波段組合要先去那邊加一份新配方並登記。

--bands / --exclude 跟 run_pca.py 一樣是波段白/黑名單 (依正規化後的波段名比對)。
recipe 只決定挑哪些像素當種子，實際分解會吃進所有載入的波段，所以要真正跳過
某個波段 (例如 Proposal 5114 不用 F1000W) 得靠 --exclude 在載入層篩掉。

用法：
    # L483：正式無星版，訓練固定 RGB＋窄波基底
    jwst_env/bin/python scripts/run_nmf.py
    # L483：把同一基底套到含星圖，連續譜星光進入三個 RGB 層
    jwst_env/bin/python scripts/run_nmf.py -p "cropped_R_*.fits" \
        -o 06_NMF_with_stars --project-with 06_NMF
    # 舊四成分盲解混（只供重現舊實驗）
    jwst_env/bin/python scripts/run_nmf.py --model blind
    jwst_env/bin/python scripts/run_nmf.py --smooth-weight 2.0     # 加強連續譜/PAH 的平滑
    # Proposal 5114：正式六層模型（預設讀 cropped starless 九波段）
    jwst_env/bin/python scripts/run_nmf.py -t "Proposal 5114"
    # 把高品質裁切區的同一基底套到全域無星圖；R_*.fits 會作 coverage mask
    jwst_env/bin/python scripts/run_nmf.py -t "Proposal 5114" \
        -p "starless_R_*.fits" --project-with 06_NMF_fixed \
        -o 06_NMF_fixed_full
"""
import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ⚠️ 必須排在所有 core.* 之前：config 會設定 CRDS_PATH / CRDS_SERVER_URL。
import config  # noqa: F401

from core.nmf import run_nmf as run_blind_nmf
from scripts.run_l483_rgb_narrow import run as run_l483_rgb_narrow
from scripts.run_n159_constrained_nmf import run as run_n159_rgb_feature

DEFAULT_TARGET = "L483"


def main():
    ap = argparse.ArgumentParser(description="對多波段影像做非負光譜解混")
    ap.add_argument("-t", "--target", default=DEFAULT_TARGET, help="target 目錄名稱")
    ap.add_argument("-i", "--input", default="Work", help="輸入目錄；相對於 target 或絕對路徑")
    ap.add_argument("-p", "--pattern", default=None,
                    help="檔名樣式；留空會依 target/model 選正式無星輸入")
    ap.add_argument("-o", "--output", default=None,
                    help="輸出目錄；留空時 L483 用 06_NMF、5114 用 06_NMF_fixed")
    ap.add_argument("--model", choices=("auto", "rgb-narrow", "rgb-feature", "blind"),
                    default="auto", help="auto 對 L483/Proposal 5114 使用各自固定模型")
    ap.add_argument("--mask-from", default=None, help="用另一組檔案決定哪些像素有效")
    ap.add_argument("-n", "--n-sub", type=int, default=300_000, help="Stage A 子樣本大小")
    ap.add_argument("--smooth-weight", type=float, default=1.0, help="全域平滑強度倍率")
    ap.add_argument("--anchor-weight", type=float, default=1.0,
                    help="全域錨定強度倍率 (Stage A 別讓 component 漂離種子身分)")
    ap.add_argument("--rel-floor", type=float, default=0.08,
                    help="逐像素相對誤差下限 (每個波段的有效誤差至少是該像素"
                         "該波段亮度的這個比例，避免同一像素跨波段動態範圍懸殊時"
                         "loss 被最亮的一兩個波段獨吞)")
    ap.add_argument("--fit-iters", type=int, default=400, help="Stage A 最多迭代輪數")
    ap.add_argument("--project-iters", type=int, default=None,
                    help="Stage B 投影輪數；L483 250、5114 200、blind 150")
    ap.add_argument("--seed", type=int, default=0, help="子樣本抽樣的亂數種子")
    ap.add_argument("--bands", default=None, help="只用這些波段，逗號分隔 (依正規化後的波段名)")
    ap.add_argument("--exclude", default=None, help="排除這些波段，逗號分隔 (例如 F1000W)")
    ap.add_argument("--project-with", default=None,
                    help="沿用既有基底，只對這次輸入（例如含星圖）投影；blind 使用"
                         " nmf_basis.npz，兩種固定模型使用 model_basis.npz")
    ap.add_argument("--fit-only", action="store_true",
                    help="只訓練並報告基底 W，不投影整張畫布；用於先檢查成分光譜")
    ap.add_argument("--standardize-bands", action="store_true",
                    help="以各波段第 90 百分位正比例標準化擬合；輸出基底仍用原始波段單位")
    ap.add_argument("--feature-pure-seeds", action="store_true",
                    help="Proposal 5114：種子只保留自身窄頻/PAH 特徵，其他特徵改用鄰近連續譜")
    ap.add_argument("--feature-exclusive", action="store_true",
                    help="Proposal 5114：整個訓練期間限制診斷波段過剩只由對應成分承接")
    args = ap.parse_args()

    def _split(value):
        return [v.strip() for v in value.split(",") if v.strip()] if value else []

    try:
        if args.model == "auto":
            model = {"L483": "rgb-narrow", "Proposal 5114": "rgb-feature"}.get(
                args.target, "blind"
            )
        else:
            model = args.model
        pattern = args.pattern or (
            "cropped_starless_R_*.fits" if model == "rgb-feature"
            else "starless_cropped_R_*.fits"
        )
        if model == "rgb-narrow":
            if args.target != "L483":
                raise ValueError("RGB＋窄波固定模型目前只定義給 L483。")
            incompatible = (args.mask_from or args.bands or args.exclude or args.fit_only
                            or args.standardize_bands or args.feature_pure_seeds
                            or args.feature_exclusive)
            if incompatible:
                raise ValueError("RGB＋窄波模式不接受 blind NMF 的遮罩/波段篩選/訓練選項。")
            run_l483_rgb_narrow(
                args.target, input_dir=args.input, pattern=pattern,
                output=args.output or "06_NMF", project_iters=args.project_iters or 250,
                basis_from=args.project_with, rel_floor=args.rel_floor,
            )
        elif model == "rgb-feature":
            if args.target != "Proposal 5114":
                raise ValueError("RGB＋特徵固定模型目前只定義給 Proposal 5114。")
            incompatible = (args.mask_from or args.bands or args.exclude or args.fit_only
                            or args.standardize_bands or args.feature_pure_seeds
                            or args.feature_exclusive)
            if incompatible:
                raise ValueError("RGB＋特徵模式不接受 blind NMF 的遮罩/波段篩選/訓練選項。")
            run_n159_rgb_feature(
                args.target, input_dir=args.input, pattern=pattern,
                output=args.output or ("06_NMF_fixed_full" if pattern == "starless_R_*.fits"
                                       else "06_NMF_fixed"),
                project_iters=args.project_iters or 200,
                basis_from=args.project_with, rel_floor=args.rel_floor,
            )
        else:
            run_blind_nmf(
                args.target, input_dir=args.input, pattern=pattern, out_dir=args.output,
                mask_pattern=args.mask_from, n_sub=args.n_sub, smooth_weight=args.smooth_weight,
                anchor_weight=args.anchor_weight, rel_floor=args.rel_floor, fit_iters=args.fit_iters,
                project_iters=args.project_iters or 150, seed=args.seed,
                project_with=args.project_with, bands=_split(args.bands),
                exclude=_split(args.exclude), fit_only=args.fit_only,
                standardize_bands=args.standardize_bands,
                feature_pure_seeds=args.feature_pure_seeds,
                feature_exclusive=args.feature_exclusive,
            )
    except Exception as exc:
        print(f"\n❌ NMF 失敗: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
