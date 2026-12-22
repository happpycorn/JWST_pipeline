"""
Stage 7 驅動腳本：對疊合成品做 Richardson-Lucy 解捲積。

PSF 是從影像自己的星點量出來的「有效 PSF」，不是 WebbPSF 的理論 PSF ——
成品經過重投影、羽化與疊合會多抹一層，理論 PSF 太窄，用它去解會過度銳化。
細節見 core/deconv.py 開頭。

用法：
    jwst_env/bin/python scripts/run_deconv.py path/to/image.fits
    jwst_env/bin/python scripts/run_deconv.py image.fits -n 25 --size 41
    jwst_env/bin/python scripts/run_deconv.py image.fits -o /somewhere/else
"""
import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ⚠️ 必須排在所有 core.* 之前：config 會設定 CRDS_PATH / CRDS_SERVER_URL。
import config  # noqa: F401

from core.deconv import run_deconv


def main():
    ap = argparse.ArgumentParser(description="對疊合成品做解捲積")
    ap.add_argument("image", help="輸入的 FITS 影像")
    ap.add_argument("-n", "--iterations", type=int, default=15,
                    help="Richardson-Lucy 迭代次數 (預設 15)。越多越銳利，"
                         "但也越放大雜訊、在亮源周圍產生振鈴")
    ap.add_argument("-o", "--output", default=None,
                    help="輸出目錄，預設是輸入檔旁邊的 07_Deconv/")
    ap.add_argument("--size", type=int, default=31, help="PSF 切片邊長 (像素，會取奇數)")
    ap.add_argument("--fwhm", type=float, default=3.0, help="偵星用的 FWHM 初值 (像素)")
    ap.add_argument("--nsigma", type=float, default=20.0,
                    help="偵星門檻，背景雜訊的幾倍 (預設 20，只要夠亮的星)")
    ap.add_argument("--max-stars", type=int, default=200, help="最多用幾顆星建 PSF")
    ap.add_argument("--tile", type=int, default=1024, help="解捲積的分塊邊長")
    ap.add_argument("--psf", default=None,
                    help="改用外部 PSF FITS (例如 make_psf.py 產生的理論 PSF)。"
                         "不給則從影像自己的星點量經驗 PSF")

    args = ap.parse_args()
    try:
        run_deconv(args.image, out_dir=args.output, num_iter=args.iterations,
                   size=args.size, fwhm=args.fwhm, nsigma=args.nsigma,
                   max_stars=args.max_stars, tile=args.tile, psf_path=args.psf)
    except Exception as exc:
        print(f"\n❌ 解捲積失敗: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
