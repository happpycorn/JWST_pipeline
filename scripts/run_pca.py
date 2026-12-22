"""
Stage 6 驅動腳本：把 05_Aligned 的多波段成品做 PCA 降維。

用法：
    jwst_env/bin/python scripts/run_pca.py                       # 05_Aligned，前 3 個主成分
    jwst_env/bin/python scripts/run_pca.py -n 5                  # 取前 5 個
    jwst_env/bin/python scripts/run_pca.py -i 05_Cropped         # 換一批輸入 (相對 target)
    jwst_env/bin/python scripts/run_pca.py -i /path/to/crops -p "*.fits" -o 06_PCA_crop

星點層要用星雲層算出來的同一組基底投影，兩者的分數才落在同一組座標上、可以
直接相加還原成整張圖：

    jwst_env/bin/python scripts/run_pca.py -n 6 -i Croped -p "starmask_cropped_R_*.fits" \
        --mask-from "cropped_R_0*.fits" --project-with 06_PCA_starless_raw \
        --additive -o 06_PCA_stars_raw
"""
import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ⚠️ 必須排在所有 core.* 之前：config 會設定 CRDS_PATH / CRDS_SERVER_URL。
import config  # noqa: F401

from core.pca import run_pca

TARGET = "Proposal 5114"

# 這批資料裡的 MIRI 波段。提供 --exclude MIRI 這個捷徑，是因為 MIRI 的解析度與
# 訊噪比都比 NIRCam 差一截，而且它覆蓋範圍最小 (F2100W 在裁切區裡有 18% 沒資料)，
# 留著會同時拉低成品品質與有效像素數。
MIRI_BANDS = ["F770W", "F1000W", "F1280W", "F1500W", "F2100W"]


def _split(value):
    return [v.strip() for v in value.split(",") if v.strip()] if value else []


def main():
    ap = argparse.ArgumentParser(description="對多波段影像做 PCA 降維")
    ap.add_argument("-T", "--object", default=TARGET,
                    help=f"觀測目標的資料夾名稱，留空用預設 {TARGET!r}")
    ap.add_argument("-n", "--components", type=int, default=3, help="取前幾個主成分")
    ap.add_argument("-i", "--input", default=None,
                    help="輸入目錄；絕對路徑或相對於 target。留空用 05_Aligned")
    ap.add_argument("-p", "--pattern", default="*.fits", help="檔名樣式")
    ap.add_argument("-o", "--output", default=None, help="輸出目錄，留空用 06_PCA")
    ap.add_argument("--normalize", choices=["none", "percentile", "minmax"], default="none",
                    help="把分數映射到 [0,1]。percentile 會截掉兩端極值，minmax 不截斷")
    ap.add_argument("--norm-pct", type=float, default=0.1,
                    help="percentile 模式下每端截掉的百分比 (預設 0.1)")
    ap.add_argument("--target", default="0,1",
                    help="正規化後的目標區間，例如 0.2,0.8 可在兩端各留 20%% 拉伸空間")
    ap.add_argument("--nan-fill", type=float, default=None,
                    help="把無資料的 NaN 換成這個值。留空保留 NaN")
    ap.add_argument("--bands", default=None,
                    help="只用這些波段，逗號分隔 (例如 F115W,F140M)")
    ap.add_argument("--exclude", default=None,
                    help=f"排除這些波段，逗號分隔。用 MIRI 可一次排除 {','.join(MIRI_BANDS)}")
    ap.add_argument("--mask-from", default=None,
                    help="用另一組檔案決定哪些像素有效 (例如去星版要用原始檔當遮罩)")
    ap.add_argument("--project-with", default=None,
                    help="沿用既有的 pca_basis.npz 只做投影，不重新解特徵。"
                         "可給目錄或檔案路徑")
    ap.add_argument("--additive", action="store_true",
                    help="輸入是可加圖層 (例如星點層)：投影時不減平均，"
                         "算出來的分數可以直接跟主基底的分數相加")
    args = ap.parse_args()

    exclude = _split(args.exclude)
    if any(x.upper() == "MIRI" for x in exclude):
        exclude = [x for x in exclude if x.upper() != "MIRI"] + MIRI_BANDS

    try:
        run_pca(args.object, n_components=args.components, input_dir=args.input,
                pattern=args.pattern, out_dir=args.output,
                normalize=args.normalize, norm_pct=args.norm_pct, nan_fill=args.nan_fill,
                bands=_split(args.bands), exclude=exclude, mask_pattern=args.mask_from,
                out_range=tuple(float(v) for v in args.target.split(",")),
                project_with=args.project_with, center=not args.additive)
    except Exception as exc:
        print(f"\n❌ PCA 失敗: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
