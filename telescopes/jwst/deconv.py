"""
Stage 7：對疊合成品做解捲積。

為什麼用「經驗 PSF」而不是 WebbPSF 的理論 PSF
--------------------------------------------------------------------------
成品經過 dither、重投影、距離變換羽化、以及加權 kappa-sigma 疊合，這一連串
處理本身就會抹一層。所以成品上的**有效 PSF 比單張曝光的 PSF 更寬**，直接拿
WebbPSF 依 filter+detector 算出來的理論 PSF 去解捲積，等於用一個太窄的核心去
除，結果會過度銳化、在亮星周圍拉出黑環。

這裡改成從成品自己的星點量出 PSF (photutils 的 EPSFBuilder)。量到的東西天生
就包含了上述所有效應，是名副其實的「有效 PSF」。代價是需要視野裡有夠多、夠
孤立、又沒有飽和的星點 —— 對球狀星團和恆星形成區都不成問題。

⚠️ EPSFBuilder 預設 oversampling=4，會做出比影像更細的 PSF。解捲積的核心必須
跟資料在同一個像素尺度上，所以這裡固定用 oversampling=1。

Richardson-Lucy 的兩個前提
--------------------------------------------------------------------------
RL 假設 Poisson 統計，要求資料非負。但天文成品扣完背景之後，背景區本來就有
大量負值像素，直接餵進去 RL 會發散。所以解之前先整體加一個偏移量讓最小值為
正，解完再扣回來 —— 這是線性平移，不影響卷積關係。

無資料的 NaN 也不能直接進 RL。先記下遮罩、填成背景值，解完再把 NaN 寫回去。

迭代次數沒有「正確答案」：次數越多越銳利，但也越放大雜訊、在亮源周圍產生
振鈴。預設 15 次是保守值，實際要看成品自己決定。
"""

import os
import time
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.nddata import NDData
from astropy.stats import SigmaClip, mad_std, sigma_clipped_stats
from astropy.table import Table
from photutils.background import Background2D, MedianBackground
from photutils.detection import DAOStarFinder
from photutils.psf import EPSFBuilder, extract_stars
from skimage.restoration import richardson_lucy

from config import STPSF_DATA, STPSF_PYTHON
from telescopes.jwst.settings import DECONV_PSF_FOV, DECONV_PSF_SIZE, PCA_TMP_DIR


def _background(data):
    """回傳 (中位背景, 雜訊)，用 sigma-clip 避開星點與星雲。"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, med, _ = sigma_clipped_stats(data, sigma=3.0, maxiters=5)
    return float(med), float(mad_std(data, ignore_nan=True))


def _pick_stars(data, fwhm, threshold, size, max_stars, edge, sat_frac):
    """
    挑出適合拿來建 PSF 的星點：夠亮、沒飽和、離邊界夠遠、而且周圍沒有鄰居。

    「沒有鄰居」這條在球狀星團裡最要緊 —— 核心區擠到星點互相重疊，那種切片
    做出來的 PSF 會被鄰星的翼撐胖。寧可只用外圍稀疏區的星，數量少但乾淨。
    """
    finite = np.isfinite(data)
    peak_max = np.nanpercentile(data[finite], 99.999) * sat_frac

    finder = DAOStarFinder(fwhm=fwhm, threshold=threshold, exclude_border=True)
    src = finder(np.where(finite, data, 0.0))
    if src is None or len(src) == 0:
        raise ValueError("偵測不到任何星點，無法建立經驗 PSF。")

    ny, nx = data.shape
    half = size // 2
    keep = (
        (src["xcentroid"] > edge)
        & (src["xcentroid"] < nx - edge)
        & (src["ycentroid"] > edge)
        & (src["ycentroid"] < ny - edge)
        & (src["peak"] < peak_max)
    )
    src = src[keep]
    if len(src) == 0:
        raise ValueError("所有偵測到的星點不是太靠近邊界就是疑似飽和。")

    # 由亮到暗排序後，逐一挑選並剔除彼此距離小於一個切片寬度的候選 (避免鄰星污染)。
    src.sort("flux", reverse=True)
    xs = np.asarray(src["xcentroid"], dtype=float)
    ys = np.asarray(src["ycentroid"], dtype=float)
    chosen_x, chosen_y = [], []
    min_sep = size * 1.5
    for x, y in zip(xs, ys):
        if chosen_x:
            d = np.hypot(np.array(chosen_x) - x, np.array(chosen_y) - y)
            if d.min() < min_sep:
                continue
        chosen_x.append(x)
        chosen_y.append(y)
        if len(chosen_x) >= max_stars:
            break

    return Table({"x": chosen_x, "y": chosen_y}), len(src)


def measure_epsf(
    data, fwhm=3.0, nsigma=20.0, size=31, max_stars=200, sat_frac=0.6, maxiters=8, bkg_box=64
):
    """
    從影像本身量出有效 PSF，回傳 (psf, 診斷資訊)。

    psf 已經正規化成總和為 1、尺寸為奇數，可直接當解捲積的核心。
    """
    med, noise = _background(data)
    threshold = med + nsigma * noise
    size = size | 1  # 強制奇數，PSF 才有明確中心

    stars_tbl, n_cand = _pick_stars(
        data, fwhm, threshold, size, max_stars, edge=size, sat_frac=sat_frac
    )
    print(f"    🔭 候選星點 {n_cand:,} 個，挑出 {len(stars_tbl)} 個孤立且未飽和的")

    # 扣的是「二維背景模型」而不是單一中位數。星團與星雲的背景本來就隨位置
    # 變化，用一個常數扣不乾淨，殘留的部分會在疊出來的 PSF 上留成平台。
    filled = np.where(np.isfinite(data), data, med)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bkg = Background2D(
            filled,
            box_size=bkg_box,
            filter_size=3,
            sigma_clip=SigmaClip(sigma=3.0),
            bkg_estimator=MedianBackground(),
        )
    clean = filled - bkg.background
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stars = extract_stars(NDData(data=clean), stars_tbl, size=size)
        # oversampling=1：核心必須跟影像同像素尺度，見模組開頭說明。
        builder = EPSFBuilder(oversampling=1, maxiters=maxiters, progress_bar=False)
        epsf, fitted = builder(stars)

    psf = np.asarray(epsf.data, dtype=np.float64)
    psf[~np.isfinite(psf)] = 0.0
    psf[psf < 0] = 0.0  # RL 的核心不能有負值
    total = psf.sum()
    if total <= 0:
        raise ValueError("建出來的 PSF 總和非正，無法使用。")
    psf /= total
    psf, pedestal = _strip_pedestal(psf)

    wing = _wing_ratio(psf)

    info = {
        "n_stars_used": len(fitted),
        "n_candidates": n_cand,
        "background": med,
        "noise": noise,
        "psf_size": psf.shape[0],
        "pedestal": pedestal,
        "wing_ratio": wing,
    }
    return psf, info


def _wing_ratio(psf, frac=0.75):
    """外圈平均值相對峰值的比例。這是判斷 PSF 乾不乾淨最有用的單一數字：
    真實 PSF 在切片邊緣該接近零，比值偏高代表殘留了背景或鄰星的貢獻。"""
    c = psf.shape[0] // 2
    yy, xx = np.mgrid[: psf.shape[0], : psf.shape[1]]
    outer = np.hypot(yy - c, xx - c) > frac * c
    return float(psf[outer].mean() / psf.max()) if outer.any() else 0.0


def _strip_pedestal(psf, frac=0.8):
    """
    扣掉 PSF 外圈的常數平台並重新正規化。

    切片裡沒扣乾淨的局部背景與鄰星，會在疊出來的 PSF 上留下一層近乎均勻的
    底。那層底非常傷：Richardson-Lucy 會把它當成星光的一部分，於是在每顆星
    周圍挖掉一塊 PSF 大小的方形凹陷 —— 實測就是這樣，暗方塊的尺寸剛好等於
    PSF 邊長。

    真實 PSF 在切片邊緣應該已經衰減到接近零，所以最外圈的中位數可以直接當作
    這層底的估計值。扣完把負值歸零再正規化。
    """
    c = psf.shape[0] // 2
    yy, xx = np.mgrid[: psf.shape[0], : psf.shape[1]]
    r = np.hypot(yy - c, xx - c)
    outer = r >= frac * c
    pedestal = float(np.median(psf[outer])) if outer.any() else 0.0
    cleaned = np.clip(psf - pedestal, 0.0, None)
    total = cleaned.sum()
    if total <= 0:
        raise ValueError("扣掉平台後 PSF 全空，可能是星點挑選有問題。")
    return cleaned / total, pedestal


def _psf_fwhm(psf):
    """量 PSF 的半高全寬 (像素)，用等效面積換算，比擬合穩健。"""
    peak = psf.max()
    area = float((psf >= peak / 2).sum())
    return 2.0 * np.sqrt(area / np.pi)


def deconvolve(data, psf, num_iter=15, tile=1024, pad=None, tmp_dir=None):
    """
    分塊做 Richardson-Lucy，回傳與輸入同尺寸的結果。

    分塊是為了記憶體：RL 內部用 FFT，整張 242 Mpix 一次做會爆掉。相鄰塊之間
    留 pad 的重疊，只保留每塊中央的有效區，避免 FFT 的邊界效應在拼接處留下
    格線。pad 預設取 PSF 尺寸的三倍，讓邊界的振鈴在丟棄區裡衰減完。
    """
    ph = psf.shape[0]
    pad = pad or max(3 * ph, 32)
    ny, nx = data.shape

    nan_mask = ~np.isfinite(data)
    med, _ = _background(data)
    filled = np.where(nan_mask, med, data).astype(np.float32)

    # RL 要求非負。整體平移是線性的，不影響卷積關係，解完原樣扣回。
    offset = float(filled.min())
    shift = -offset + 1e-6 if offset <= 0 else 0.0
    if shift:
        filled += shift

    tmp_dir = Path(tmp_dir or PCA_TMP_DIR)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out = np.memmap(tmp_dir / "deconv.dat", dtype=np.float32, mode="w+", shape=data.shape)

    ntile = ((ny + tile - 1) // tile) * ((nx + tile - 1) // tile)
    done = 0
    for y0 in range(0, ny, tile):
        for x0 in range(0, nx, tile):
            y1, x1 = min(y0 + tile, ny), min(x0 + tile, nx)
            ay0, ax0 = max(y0 - pad, 0), max(x0 - pad, 0)
            ay1, ax1 = min(y1 + pad, ny), min(x1 + pad, nx)

            block = filled[ay0:ay1, ax0:ax1].astype(np.float64)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rec = richardson_lucy(block, psf, num_iter=num_iter, clip=False)

            out[y0:y1, x0:x1] = rec[y0 - ay0 : y1 - ay0, x0 - ax0 : x1 - ax0].astype(np.float32)
            done += 1
            print(f"    [解捲積] {done}/{ntile} 塊", flush=True)

    out.flush()
    result = np.array(out, dtype=np.float32)
    if shift:
        result -= shift
    result[nan_mask] = np.nan
    del out
    return result


def _save_report(psf, info, before, after, out_dir: Path, label: str):
    """畫出 PSF、徑向剖面、以及同一塊區域的解捲積前後對照。圖內文字用英文。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 10))

    ax = axes[0, 0]
    shown = np.log10(np.maximum(psf, psf.max() * 1e-5))
    ax.imshow(shown, origin="lower", cmap="magma")
    ax.set_title(f"Empirical PSF  ({psf.shape[0]}x{psf.shape[0]} px, log)")
    ax.set_xticks([])
    ax.set_yticks([])

    ax = axes[0, 1]
    c = psf.shape[0] // 2
    yy, xx = np.mgrid[: psf.shape[0], : psf.shape[1]]
    r = np.hypot(yy - c, xx - c).ravel()
    ax.plot(r, psf.ravel() / psf.max(), ".", ms=2, alpha=0.5)
    ax.set_yscale("log")
    ax.set_xlabel("radius (px)")
    ax.set_ylabel("normalised intensity")
    ax.set_title(f"Radial profile  (FWHM {_psf_fwhm(psf):.2f} px)")
    ax.grid(alpha=0.3)

    finite = np.isfinite(before)
    lo, hi = np.nanpercentile(before[finite], [5, 99.7]) if finite.any() else (0, 1)
    for ax, img, name in ((axes[1, 0], before, "before"), (axes[1, 1], after, "after")):
        ax.imshow(img, origin="lower", cmap="gray", vmin=lo, vmax=hi)
        ax.set_title(f"{name}  ({img.shape[1]}x{img.shape[0]} px crop)")
        ax.set_xticks([])
        ax.set_yticks([])

    origin = (
        f"{info['n_stars_used']} stars, {info['n_candidates']:,} candidates"
        if info.get("n_stars_used")
        else f"PSF from {info.get('source', 'file')}"
    )
    fig.suptitle(f"{label} — {origin}, {info['num_iter']} RL iterations")
    fig.tight_layout()
    path = out_dir / "deconv_report.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make_theoretical_psf(instrument, filt, match_image, out_path, size=None, fov=None):
    """
    以子行程呼叫 `Toolkit/stpsf_models.py stamp` 產生理論 PSF，回傳輸出路徑。

    跨虛擬環境是刻意的：stpsf 要求 numpy<2.4.0 而管線這邊是 2.4.4，裝在一起
    會把 numpy 降級。用子行程 + FITS 檔當介面，兩邊互不干擾。

    instrument 接受 MAST 的寫法 (例如 "NIRCAM/IMAGE")，會轉成 stpsf 的類別名。
    """
    import subprocess

    name = str(instrument).split("/")[0].upper()
    mapped = {"NIRCAM": "NIRCam", "MIRI": "MIRI", "NIRISS": "NIRISS"}.get(name)
    if not mapped:
        raise ValueError(f"不支援的儀器 {instrument}，無法產生理論 PSF。")

    py, data = Path(STPSF_PYTHON), Path(STPSF_DATA)
    if not py.is_file():
        raise FileNotFoundError(f"找不到 stpsf 環境的直譯器 {py}")
    if not data.is_dir():
        raise FileNotFoundError(f"找不到 stpsf 資料目錄 {data}")

    script = Path(__file__).resolve().parents[2] / "Toolkit" / "stpsf_models.py"
    cmd = [
        str(py),
        str(script),
        "stamp",
        "--instrument",
        mapped,
        "--filter",
        str(filt),
        "--match",
        str(match_image),
        "-o",
        str(out_path),
        "--size",
        str(size or DECONV_PSF_SIZE),
        "--fov",
        str(fov or DECONV_PSF_FOV),
    ]
    env = dict(os.environ, STPSF_PATH=str(data))
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    for line in res.stdout.splitlines():
        print(f"    {line}")
    if res.returncode != 0:
        raise RuntimeError(
            f"stpsf_models.py stamp 失敗 (exit {res.returncode}):\n{res.stderr[-800:]}"
        )
    return Path(out_path)


def _load_psf(path):
    """讀入外部提供的 PSF (例如 stpsf_models.py 用 STPSF 算出來的理論 PSF)。"""
    with fits.open(path) as h:
        psf = np.asarray(h[0].data, dtype=np.float64)
        hdr = h[0].header
    psf[~np.isfinite(psf)] = 0.0
    psf = np.clip(psf, 0.0, None)
    if psf.sum() <= 0:
        raise ValueError(f"{path} 的 PSF 總和非正。")
    if psf.shape[0] % 2 == 0 or psf.shape[1] % 2 == 0:
        psf = psf[
            : psf.shape[0] | 1 if psf.shape[0] % 2 else psf.shape[0],
            : psf.shape[1] | 1 if psf.shape[1] % 2 else psf.shape[1],
        ]
    psf /= psf.sum()
    info = {
        "n_stars_used": 0,
        "n_candidates": 0,
        "psf_size": psf.shape[0],
        "source": str(hdr.get("PSFSRC", "external")),
        "pedestal": 0.0,
        "wing_ratio": _wing_ratio(psf),
    }
    return psf, info, hdr


def run_deconv(
    image_path,
    out_dir=None,
    num_iter=15,
    size=31,
    fwhm=3.0,
    nsigma=20.0,
    max_stars=200,
    tile=1024,
    crop=400,
    psf_path=None,
):
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"找不到輸入影像 {image_path}")
    out_dir = Path(out_dir) if out_dir else image_path.parent / "07_Deconv"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"🎯 輸入: {image_path.name}")
    with fits.open(image_path, memmap=False) as h:
        ext = 0 if h[0].data is not None else 1
        data = np.asarray(h[ext].data, dtype=np.float32)
        header = h[ext].header
    print(
        f"📏 影像 {data.shape[1]} x {data.shape[0]}"
        f"（{data.size / 1e6:.0f} Mpix），NaN {int(np.isnan(data).sum()):,}"
    )

    t0 = time.perf_counter()
    if psf_path:
        print(f"\n📐 讀入外部 PSF: {Path(psf_path).name}")
        psf, info, psf_hdr = _load_psf(psf_path)
        info["num_iter"] = num_iter
        fw = _psf_fwhm(psf)
        print(
            f"    ✅ 來源 {info['source']}，{psf.shape[0]}x{psf.shape[0]}，"
            f"FWHM {fw:.2f} px，外翼/峰值 {info['wing_ratio']:.2e}"
        )
        if psf_hdr.get("PSFPIXSC"):
            print(
                f'    📏 PSF 像素尺度 {psf_hdr["PSFPIXSC"]:.6f} "/px'
                f"（原生 {psf_hdr.get('PSFNATSC', float('nan')):.6f}）"
            )
    else:
        print("\n🔬 從影像本身量測有效 PSF...")
        psf, info = measure_epsf(data, fwhm=fwhm, nsigma=nsigma, size=size, max_stars=max_stars)
        info["num_iter"] = num_iter
        fw = _psf_fwhm(psf)
        print(
            f"    ✅ PSF {psf.shape[0]}x{psf.shape[0]}，FWHM {fw:.2f} px，"
            f"用了 {info['n_stars_used']} 顆星"
        )
        print(
            f"    📉 扣掉外圈平台 {info['pedestal']:.3e}，殘餘外翼/峰值 = {info['wing_ratio']:.2e}"
        )
        if info["wing_ratio"] > 1e-3:
            print(
                "    ⚠️ 外翼仍偏高，RL 可能在星點周圍挖出方形凹陷。"
                "可調大 --size 或提高 --nsigma 只用更亮的星。"
            )

    fits.writeto(out_dir / "psf_used.fits", psf.astype(np.float32), overwrite=True)

    print(f"\n✨ Richardson-Lucy 解捲積（{num_iter} 次迭代，分塊 {tile}）...")
    result = deconvolve(data, psf, num_iter=num_iter, tile=tile)

    hdr = header.copy()
    hdr["DCONVIT"] = (num_iter, "Richardson-Lucy iterations")
    hdr["DCONVPSF"] = (psf.shape[0], "empirical PSF size in pixels")
    hdr["DCONVFWH"] = (float(fw), "empirical PSF FWHM in pixels")
    hdr["DCONVNST"] = (int(info["n_stars_used"]), "stars used to build the PSF")
    hdr["DCONVSRC"] = (info.get("source", "empirical"), "where the PSF came from")
    out_path = out_dir / f"{image_path.stem}_deconv.fits"
    fits.writeto(out_path, result, hdr, overwrite=True)
    print(f"    💾 {out_path.name}")

    cy, cx = data.shape[0] // 2, data.shape[1] // 2
    sl = (slice(cy - crop, cy + crop), slice(cx - crop, cx + crop))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rep = _save_report(psf, info, data[sl], result[sl], out_dir, image_path.stem)
    print(f"    🖼️  {rep.name}")

    print(f"\n🎉 解捲積完成，耗時 {(time.perf_counter() - t0) / 60:.1f} 分")
    print(f"   成品位於 {out_dir}")
    return out_path
