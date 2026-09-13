"""
Stage 6alt 驅動腳本：對多波段成品做 Spectral-Smooth NMF 盲解混。

recipe (種子/平滑配方) 是綁定特定波段組合寫死的，見 core/nmf.py 的 RECIPES
登記表——目前內建 L483 (F115W/F187N/F200W/F335M/F444W/F470N) 與 Proposal 5114
(NIRCam：F115W/F140M/F210M/F212N/F300M/F335M/F360M/F460M/F470N) 兩份。沒指定
recipe 時會用 target 名稱去 RECIPES 挑，挑不到才退回 L483 的 DEFAULT_RECIPE。
換一批波段組合要先去那邊加一份新配方並登記。

--bands / --exclude 跟 run_pca.py 一樣是波段白/黑名單 (依正規化後的波段名比對)。
recipe 只決定挑哪些像素當種子，實際分解會吃進所有載入的波段，所以要真正跳過
某個波段 (例如 Proposal 5114 不用 F1000W) 得靠 --exclude 在載入層篩掉。

用法：
    jwst_env/bin/python run_nmf.py                        # target=L483，預設輸入 Work/starless_cropped_R_*.fits
    jwst_env/bin/python run_nmf.py -t L483 -i Work -p "starless_cropped_R_*.fits"
    jwst_env/bin/python run_nmf.py --smooth-weight 2.0     # 加強連續譜/PAH 的平滑
    # Proposal 5114：用 05_Aligned 的對齊成品，跳過 F1000W
    jwst_env/bin/python run_nmf.py -t "Proposal 5114" -i 05_Aligned -p "aligned_*.fits" --exclude F1000W
"""
import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ⚠️ 必須排在所有 core.* 之前：config 會設定 CRDS_PATH / CRDS_SERVER_URL。
import config  # noqa: F401

from core.nmf import run_nmf

DEFAULT_TARGET = "L483"


def main():
    ap = argparse.ArgumentParser(description="對多波段影像做 Spectral-Smooth NMF 盲解混")
    ap.add_argument("-t", "--target", default=DEFAULT_TARGET, help="target 目錄名稱")
    ap.add_argument("-i", "--input", default="Work", help="輸入目錄；相對於 target 或絕對路徑")
    ap.add_argument("-p", "--pattern", default="starless_cropped_R_*.fits", help="檔名樣式")
    ap.add_argument("-o", "--output", default=None, help="輸出目錄，留空用 06_NMF")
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
    ap.add_argument("--project-iters", type=int, default=150, help="Stage B 每個橫帶的投影迭代輪數")
    ap.add_argument("--seed", type=int, default=0, help="子樣本抽樣的亂數種子")
    ap.add_argument("--bands", default=None, help="只用這些波段，逗號分隔 (依正規化後的波段名)")
    ap.add_argument("--exclude", default=None, help="排除這些波段，逗號分隔 (例如 F1000W)")
    ap.add_argument("--project-with", default=None,
                    help="沿用既有的 nmf_basis.npz，跳過 Stage A 訓練，只對這次的輸入"
                         "(例如含星圖) 做投影。可給目錄或檔案路徑")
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
        run_nmf(args.target, input_dir=args.input, pattern=args.pattern, out_dir=args.output,
                mask_pattern=args.mask_from, n_sub=args.n_sub, smooth_weight=args.smooth_weight,
                anchor_weight=args.anchor_weight, rel_floor=args.rel_floor, fit_iters=args.fit_iters,
                project_iters=args.project_iters, seed=args.seed, project_with=args.project_with,
                bands=_split(args.bands), exclude=_split(args.exclude), fit_only=args.fit_only,
                standardize_bands=args.standardize_bands,
                feature_pure_seeds=args.feature_pure_seeds,
                feature_exclusive=args.feature_exclusive)
    except Exception as exc:
        print(f"\n❌ NMF 失敗: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
