"""
Stage 6：把多波段濃縮成少數幾個主成分 (PCA)。

輸入是 05_Aligned/aligned_<波段>.fits —— 所有波段都已經在同一張畫布、同一個
WCS 上。輸出是前 N 個主成分，各自一張 FITS，外加一張 RGB 預覽圖。

⚠️ 關於「哪些像素算有效」
--------------------------------------------------------------------------
05_Aligned 的成品在足跡外保留 NaN，並附一張 FOOTPRINT extension
(settings.ALIGNMENT_PRESERVE_NAN)，足跡內的小缺口則已經內插補好。所以 NaN 就是
「沒有觀測到」。

值剛好是 0.0 的像素也當成無資料。ALIGNMENT_PRESERVE_NAN 關掉時足跡外會寫成
0.0，Siril 裁切或轉檔後的影像也常把缺值寫成 0.0。這個判斷是安全的：實測
aligned 成品裡最小的非零絕對值是 1.26e-4，真實的浮點測量值不會剛好落在 0.0。

視野較小的波段 (例如 MIRI) 邊緣有大片無資料。如果當成真實測量值餵給 PCA，會在
無覆蓋區產生假的跨波段相關性。

只有「每個波段都有覆蓋」的像素才會進入 PCA (取交集)，其餘位置在輸出裡
寫成 NaN。

演算法
--------------------------------------------------------------------------
記憶體裝不下所有波段的完整畫布 (15 × 242 Mpix)，所以分兩趟、每趟逐橫帶掃過畫布：

  第一趟：累加有效像素數、各波段總和、以及波段對波段的交叉乘積矩陣，
          據此算出平均、標準差與「相關係數矩陣」。
  第二趟：把每個橫帶標準化後投影到前 N 個特徵向量上，逐塊寫進 memmap。

用相關係數矩陣 (而不是共變異數矩陣) 是刻意的：MIRI 與 NIRCam 的通量尺度差好
幾個數量級，不先標準化的話第一主成分會完全由最亮的那個波段主導，變成只是那
個波段的複製品。
"""

import glob
import re
import time
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits

from config import ROOT_DIR
from telescopes.jwst.settings import PCA_CHUNK_ROWS, PCA_TMP_DIR

NO_DATA = 0.0
BASIS_NAME = "pca_basis.npz"


def _band_name(path) -> str:
    """從檔名取出波段名稱。容忍各種前綴，因為輸入不見得來自 05_Aligned。"""
    stem = Path(path).stem
    for prefix in ("aligned_", "cropped_", "crop_"):
        if stem.startswith(prefix):
            return stem[len(prefix) :]
    return stem


def _load_conversion_map(in_dir: Path):
    """
    還原 Siril 轉檔時被換掉的波段名稱。

    Siril 匯入序列時會把檔案改名成 R_00001.fits、R_00002.fits…，並把對應關係寫
    進 <序列名>_conversion.txt，格式是：

        'C:\\...\\05_Aligned\\aligned_F115W.fits' -> 'R_00001.fits'

    沒有這張表的話，PCA 報告與載荷圖上的波段就只會是無意義的流水號，等於看不
    出哪個主成分由哪個波長主導。對應表通常留在序列檔的上一層，所以這裡連輸入
    目錄的父目錄一起找。
    """
    for d in (in_dir, in_dir.parent):
        for path in sorted(d.glob("*conversion.txt")):
            mapping = {}
            for line in path.read_text(errors="replace").splitlines():
                m = re.match(r"^'(.+)'\s*->\s*'(.+)'\s*$", line.strip())
                if not m:
                    continue
                src = Path(m.group(1).replace("\\", "/")).stem
                dst = re.search(r"(\d+)$", Path(m.group(2)).stem)
                if dst:
                    mapping[int(dst.group(1))] = _band_name(src)
            if mapping:
                return mapping, path
    return {}, None


def _resolve_band_names(files, in_dir: Path):
    """檔名優先用 Siril 對應表還原；沒有對應表就退回從檔名直接取。"""
    mapping, path = _load_conversion_map(in_dir)
    names = []
    for f in files:
        # 只認 Siril 那種 ..._R_00001 的結尾，免得 aligned_F115W 的「115」被誤當序號。
        m = re.search(r"R_(\d+)$", Path(f).stem)
        names.append(mapping.get(int(m.group(1))) if (m and mapping) else None or _band_name(f))
    if path:
        print(f"🔗 波段名稱由 {path.name} 還原")
    return names


def _iter_chunks(n_rows: int, step: int):
    for y0 in range(0, n_rows, step):
        yield y0, min(y0 + step, n_rows)


def _read_block(hduls, y0: int, y1: int) -> np.ndarray:
    """把所有波段的同一段橫帶讀成 (n_bands, rows, cols) 的 float64。"""
    return np.stack([np.asarray(h[0].data[y0:y1], dtype=np.float64) for h in hduls])


def _valid_mask(block: np.ndarray) -> np.ndarray:
    """只有「每個波段在此都有真實觀測」的像素才算有效。

    NaN 與 0.0 都視為無資料，理由見檔案開頭。兩種都擋掉，這個函式才不必在意輸入
    的來源。
    """
    return np.all(np.isfinite(block) & (block != NO_DATA), axis=0)


def _first_pass(hduls, shape, chunk_rows: int, mask_hduls=None):
    """掃一遍算出有效像素數、各波段平均與標準差、以及相關係數矩陣。"""
    n_bands = len(hduls)
    n_rows, _ = shape

    n_valid = 0
    total = np.zeros(n_bands, dtype=np.float64)
    cross = np.zeros((n_bands, n_bands), dtype=np.float64)

    for y0, y1 in _iter_chunks(n_rows, chunk_rows):
        block = _read_block(hduls, y0, y1)
        valid = _valid_mask(_read_block(mask_hduls, y0, y1) if mask_hduls else block)
        if not valid.any():
            continue
        x = block[:, valid]  # (n_bands, n_valid_in_chunk)
        n_valid += x.shape[1]
        total += x.sum(axis=1)
        cross += x @ x.T
        print(f"    [PCA 第一趟] {y1}/{n_rows} 列，累計有效像素 {n_valid:,}", flush=True)

    if n_valid == 0:
        raise ValueError("這些波段沒有任何共同覆蓋的像素，無法做 PCA。")

    mean = total / n_valid
    cov = cross / n_valid - np.outer(mean, mean)
    std = np.sqrt(np.clip(np.diag(cov), 1e-30, None))
    corr = cov / np.outer(std, std)
    return n_valid, mean, std, corr


def _solve(corr: np.ndarray):
    """對相關係數矩陣做特徵分解，回傳由大到小排序的特徵值與特徵向量。"""
    eigvals, eigvecs = np.linalg.eigh(corr)  # eigh：對稱矩陣，保證實數解
    order = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]

    # 特徵向量的正負號在數學上是任意的。固定成「絕對值最大的那個載荷為正」，
    # 這樣同一批資料重跑時輸出的影像不會忽然整張反相。
    for k in range(eigvecs.shape[1]):
        if eigvecs[np.argmax(np.abs(eigvecs[:, k])), k] < 0:
            eigvecs[:, k] *= -1
    return eigvals, eigvecs


def _second_pass(
    hduls,
    shape,
    chunk_rows,
    mean,
    std,
    eigvecs,
    n_components,
    tmp_dir,
    mask_hduls=None,
    center: bool = True,
):
    """
    把每個橫帶標準化後投影到前 n_components 個主成分，寫進 memmap。

    center=False 是給「可加圖層」用的 —— 例如 StarNet 拆出來的星點層。因為
    原圖 = 星雲層 + 星點層，而 PCA 是線性的：

        score(原圖) = Wᵀ·(x_原 − mean)/std
                    = Wᵀ·(x_星雲 − mean)/std + Wᵀ·(x_星點/std)

    平均值已經在星雲那一項扣掉了，星點層再扣一次就會多減一份，兩層也就加不
    回原圖。所以投影可加圖層時只除以 std、不減 mean。
    """
    n_rows, n_cols = shape
    w = eigvecs[:, :n_components]  # (n_bands, k)

    tmp_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        np.memmap(tmp_dir / f"pc{k + 1}.dat", dtype=np.float32, mode="w+", shape=shape)
        for k in range(n_components)
    ]

    for y0, y1 in _iter_chunks(n_rows, chunk_rows):
        block = _read_block(hduls, y0, y1)
        valid = _valid_mask(_read_block(mask_hduls, y0, y1) if mask_hduls else block)

        for out in outputs:
            out[y0:y1, :] = np.nan  # 沒覆蓋的地方就是 NaN，不是 0

        if valid.any():
            x = block[:, valid]
            z = ((x - mean[:, None]) if center else x) / std[:, None]
            scores = w.T @ z  # (k, n_valid_in_chunk)
            for k, out in enumerate(outputs):
                plane = out[y0:y1, :]
                plane[valid] = scores[k].astype(np.float32)
                out[y0:y1, :] = plane
        print(f"    [PCA 第二趟] {y1}/{n_rows} 列", flush=True)

    for out in outputs:
        out.flush()
    return outputs


def _save_preview(outputs, out_dir: Path, stride: int = 8):
    """把前三個主成分縮圖後映射成 RGB 預覽。圖內文字一律英文。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    small = [np.asarray(o[::stride, ::stride], dtype=np.float32) for o in outputs[:3]]
    rgb = np.zeros(small[0].shape + (3,), dtype=np.float32)
    for i, plane in enumerate(small):
        finite = np.isfinite(plane)
        if not finite.any():
            continue
        lo, hi = np.percentile(plane[finite], [1.0, 99.0])
        scaled = np.clip((plane - lo) / max(hi - lo, 1e-30), 0.0, 1.0)
        rgb[..., i] = np.where(finite, scaled, 0.0)

    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(rgb, origin="lower")
    ax.set_title("PCA components 1-3 as RGB")
    ax.set_xlabel(f"x / {stride} px")
    ax.set_ylabel(f"y / {stride} px")
    fig.tight_layout()
    path = out_dir / "pca_rgb_preview.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _normalize_plane(plane: np.ndarray, mode: str, pct: float, target=(0.0, 1.0)):
    """
    把一個主成分的分數線性映射到 target 這個區間，回傳 (新陣列, lo, hi)。

    PCA 分數本身有正有負、尺度取決於特徵值，直接丟進 Siril 這類把 32-bit 浮點
    影像當作 [0, 1] 的工具會出問題。這裡只做線性映射，並把 lo/hi 寫進 FITS
    header，所以 raw = (norm - t0) / (t1 - t0) * (hi - lo) + lo 隨時能還原。

    mode="minmax" 用實際的最小最大值當錨點，一個像素都不丟；把 target 設成
    (0.2, 0.8) 就能在兩端各留 20% 的空間給後續拉伸。代價是這批資料的尾巴極長
    (最亮的像素可以到 200 倍標準差)，主體會被擠在靠近 t0 的一小段裡。

    mode="percentile" 改用兩端各 pct% 的分位數當錨點，主體因此攤得開，但超出
    範圍的像素會被截斷在 target 的兩端。
    """
    finite = np.isfinite(plane)
    if not finite.any():
        return plane, 0.0, 1.0

    values = plane[finite]
    if mode == "minmax":
        lo, hi = float(values.min()), float(values.max())
    else:
        lo, hi = (float(v) for v in np.percentile(values, [pct, 100.0 - pct]))

    t0, t1 = target
    out = t0 + (plane - lo) / max(hi - lo, 1e-30) * (t1 - t0)
    if mode != "minmax":
        np.clip(out, t0, t1, out=out, where=finite)
    return out, lo, hi


def save_panels(outputs, titles, path: Path, stride: int, ncols: int, size: tuple, high: float):
    """把每個成分各自畫成一張灰階圖排成格狀。

    RGB 合成只塞得下三個成分，而且三個通道會互相混色；要判斷後面的成分到底抓到
    什麼結構，還是得一個一個單獨看。
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # NaN 在灰階圖上預設會留白，看起來跟「很亮」難以分辨。改成明確的藍色，
    # 讓遮罩區一眼就知道是沒有資料，而不是訊號強。
    cmap = matplotlib.colormaps["gray"].with_extremes(bad="#1f3b63")
    n = len(outputs)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(size[0] * ncols, size[1] * nrows))
    axes = np.atleast_1d(axes).ravel()
    for k, ax in enumerate(axes):
        if k >= n:
            ax.axis("off")
            continue
        plane = np.asarray(outputs[k][::stride, ::stride], dtype=np.float32)
        finite = np.isfinite(plane)
        lo, hi = np.percentile(plane[finite], [1.0, high]) if finite.any() else (0.0, 1.0)
        ax.imshow(plane, origin="lower", cmap=cmap, vmin=lo, vmax=max(hi, lo + 1e-12))
        ax.set_title(titles[k])
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _save_loadings(eigvals, eigvecs, band_names, n_components, out_dir: Path):
    """畫出各波段在前幾個主成分上的載荷，這是解讀主成分物理意義的依據。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ratio = eigvals / eigvals.sum()
    ncols = min(3, n_components)  # 超過 3 個就換行，免得圖被拉得過寬
    nrows = int(np.ceil(n_components / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 5 * nrows), sharey=True)
    axes = np.atleast_1d(axes).ravel()
    y = np.arange(len(band_names))
    for k, ax in enumerate(axes):
        if k >= n_components:
            ax.axis("off")
            continue
        ax.barh(y, eigvecs[:, k])
        ax.axvline(0.0, color="black", linewidth=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(band_names, fontsize=8)
        ax.set_title(f"PC{k + 1} ({ratio[k] * 100:.1f}% var)")
        ax.set_xlabel("loading")
    fig.tight_layout()
    path = out_dir / "pca_loadings.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def run_pca(
    target: str,
    n_components: int = 3,
    chunk_rows: int = None,
    stride: int = 8,
    input_dir=None,
    pattern: str = "*.fits",
    out_dir=None,
    normalize: str = "none",
    norm_pct: float = 0.1,
    nan_fill=None,
    bands=None,
    exclude=None,
    mask_pattern: str = None,
    out_range=(0.0, 1.0),
    project_with=None,
    center: bool = True,
):
    """
    input_dir 可以是絕對路徑，或相對於 target 目錄的名稱 (例如 "05_Aligned")。
    留空則預設用 05_Aligned 的對齊成品。輸出目錄留空則用 target/06_PCA。

    normalize："none" 輸出原始分數；"percentile" 砍掉兩端各 norm_pct% 後映射到
    [0, 1]；"minmax" 用實際最小最大值映射、不截斷。轉換參數會寫進 header 的
    PCANLO / PCANHI，隨時可以還原成原始分數。

    nan_fill 給定數值時，把遮罩區的 NaN 換成該值。預設保留 NaN —— 那才誠實地
    表示「這裡沒有資料」，但 Siril 之類的工具不吃 NaN，需要時再填。

    bands / exclude 是波段名稱的白名單與黑名單 (例如 exclude=["F770W", ...] 可以
    整組拿掉 MIRI)。拿掉波段會連帶放寬遮罩：交集只在留下來的波段之間取，所以
    排除覆蓋範圍最小的那個波段，有效像素數通常會明顯上升。

    mask_pattern 指定「另一組檔案」來決定哪些像素有效，資料本身仍取自 pattern。
    需要它是因為 StarNet 這類工具會把負值截在 0、又會把無資料區填滿：去星版的
    0 可能只是被截掉的背景雜訊，而真正缺資料的地方反而被填了看似合理的數值。
    這種情況要拿「未經處理的原始檔」當遮罩來源，才不會既誤刪正常背景、又把捏
    造出來的像素當成觀測值。遮罩檔會依波段名稱和資料檔配對，順序不必一致。
    """
    chunk_rows = chunk_rows or PCA_CHUNK_ROWS
    base = Path(ROOT_DIR) / target

    if input_dir is None:
        in_dir, pattern = base / "05_Aligned", "aligned_*.fits"
    else:
        in_dir = Path(input_dir)
        if not in_dir.is_absolute():
            in_dir = base / in_dir
    if not in_dir.is_dir():
        raise FileNotFoundError(f"找不到輸入目錄 {in_dir}")

    files = sorted(glob.glob(str(in_dir / pattern)))
    if not files:
        raise FileNotFoundError(f"{in_dir} 裡沒有符合 {pattern} 的檔案。")

    band_names = _resolve_band_names(files, in_dir)

    # 篩選用「還原後的波段名」而不是檔名，這樣不必去記 Siril 的 R_000NN 流水號。
    if bands or exclude:
        keep = [
            i
            for i, n in enumerate(band_names)
            if (not bands or n in bands) and n not in (exclude or [])
        ]
        dropped = [n for i, n in enumerate(band_names) if i not in set(keep)]
        if not keep:
            raise ValueError(f"篩選後沒有剩下任何波段。可用的是：{', '.join(band_names)}")
        if dropped:
            print(f"🚫 排除 {len(dropped)} 個波段: {', '.join(dropped)}")
        files = [files[i] for i in keep]
        band_names = [band_names[i] for i in keep]

    out_dir = Path(out_dir) if out_dir else base / "06_PCA"
    if not out_dir.is_absolute():
        out_dir = base / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"🎯 目標: {target}")
    print(f"📂 輸入: {in_dir}  (樣式 {pattern})")
    print(f"📦 {len(files)} 個波段: {', '.join(band_names)}")

    mask_files = []
    if mask_pattern:
        candidates = sorted(glob.glob(str(in_dir / mask_pattern)))
        if not candidates:
            raise FileNotFoundError(f"{in_dir} 裡沒有符合遮罩樣式 {mask_pattern} 的檔案。")
        by_band = dict(zip(_resolve_band_names(candidates, in_dir), candidates))
        missing = [n for n in band_names if n not in by_band]
        if missing:
            raise FileNotFoundError(f"遮罩檔缺少這些波段：{', '.join(missing)}")
        mask_files = [by_band[n] for n in band_names]
        print(f"🎭 遮罩來源: {mask_pattern}（{len(mask_files)} 個波段）")

    hduls = [fits.open(f, memmap=True) for f in files]
    mask_hduls = [fits.open(f, memmap=True) for f in mask_files]
    try:
        shapes = {h[0].data.shape for h in hduls} | {h[0].data.shape for h in mask_hduls}
        if len(shapes) != 1:
            raise ValueError(f"各波段的畫布尺寸不一致：{shapes}")
        shape = shapes.pop()
        n_rows, n_cols = shape
        print(
            f"📏 畫布 {n_cols} x {n_rows}（{n_rows * n_cols / 1e6:.0f} Mpix），"
            f"每次處理 {chunk_rows} 列"
        )

        t0 = time.perf_counter()
        if project_with:
            # 沿用別人算好的基底，只做投影。這樣星點層與星雲層的分數落在同一組
            # 座標上，可以直接相加還原成整張圖，顏色關係也才互相可比。
            bpath = Path(project_with)
            if not bpath.is_absolute():
                bpath = base / bpath
            if bpath.is_dir():
                bpath = bpath / BASIS_NAME
            basis = np.load(bpath, allow_pickle=False)
            saved = [str(b) for b in basis["bands"]]
            if saved != band_names:
                raise ValueError(
                    "基底的波段與這次的輸入不一致。\n"
                    f"  基底: {', '.join(saved)}\n"
                    f"  輸入: {', '.join(band_names)}"
                )
            mean, std = basis["mean"], basis["std"]
            eigvals, eigvecs = basis["eigvals"], basis["eigvecs"]
            n_valid = int(basis["n_valid"])
            frac = n_valid / (n_rows * n_cols)
            print(f"♻️  沿用既有基底: {bpath}")
            print(
                f"    {'置中 (完整影像)' if center else '不置中 (可加圖層，可與主基底的分數相加)'}"
            )
        else:
            print("\n🔍 第一趟：統計有效像素與相關係數矩陣...")
            n_valid, mean, std, corr = _first_pass(hduls, shape, chunk_rows, mask_hduls or None)
            frac = n_valid / (n_rows * n_cols)
            print(f"    ✅ {len(files)} 波段共同覆蓋 {n_valid:,} 像素，佔畫布 {frac * 100:.1f}%")
            eigvals, eigvecs = _solve(corr)

        ratio = eigvals / eigvals.sum()
        print("\n📊 各主成分解釋的變異比例：")
        for k in range(min(len(eigvals), 6)):
            print(
                f"    PC{k + 1}: {ratio[k] * 100:6.2f}%  (累計 {ratio[: k + 1].sum() * 100:6.2f}%)"
            )

        print(f"\n🎨 第二趟：投影到前 {n_components} 個主成分...")
        outputs = _second_pass(
            hduls,
            shape,
            chunk_rows,
            mean,
            std,
            eigvecs,
            n_components,
            Path(PCA_TMP_DIR),
            mask_hduls or None,
            center=center,
        )

        if not project_with:
            # 把基底存成 .npz，之後投影可加圖層 (星點) 時可以原封不動沿用。
            # header 裡的 PCAL## 只有載荷，缺 mean 與 std，重建不出同一組投影。
            np.savez(
                out_dir / BASIS_NAME,
                mean=mean,
                std=std,
                eigvals=eigvals,
                eigvecs=eigvecs,
                bands=np.array(band_names),
                n_valid=n_valid,
            )
            print(f"    🧬 {BASIS_NAME}")

        header = fits.getheader(files[0])
        for k in range(n_components):
            hdr = header.copy()
            hdr["PCACOMP"] = (k + 1, "PCA component index")
            hdr["PCAVAR"] = (float(ratio[k]), "fraction of variance explained")
            hdr["PCANPIX"] = (int(n_valid), "pixels used to fit the PCA")
            for i, name in enumerate(band_names):
                hdr[f"PCAL{i:02d}"] = (float(eigvecs[i, k]), f"loading of {name}")

            plane = np.asarray(outputs[k])
            if normalize != "none":
                plane, lo, hi = _normalize_plane(plane, normalize, norm_pct, out_range)
                hdr["PCANORM"] = (normalize, "normalisation applied to the scores")
                hdr["PCANLO"] = (lo, f"score mapped to {out_range[0]}")
                hdr["PCANHI"] = (hi, f"score mapped to {out_range[1]}")
                hdr["PCANT0"] = (out_range[0], "output value of the low anchor")
                hdr["PCANT1"] = (out_range[1], "output value of the high anchor")
                if normalize != "minmax":
                    hdr["PCANPCT"] = (norm_pct, "percent clipped at each end")
            if nan_fill is not None:
                plane = np.nan_to_num(plane, nan=float(nan_fill))
                hdr["PCANFILL"] = (float(nan_fill), "value written where there is no data")

            path = out_dir / f"pca_pc{k + 1}.fits"
            fits.writeto(path, plane.astype(np.float32, copy=False), hdr, overwrite=True)
            note = (
                "" if normalize == "none" else f"  [{normalize} → {out_range[0]}..{out_range[1]}]"
            )
            print(f"    💾 {path.name}{note}")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preview = _save_preview(outputs, out_dir, stride)
            share = eigvals / eigvals.sum() * 100
            titles = [f"PC{k + 1}  ({v:.1f}% var)" for k, v in enumerate(share)]
            path = out_dir / "pca_components.png"
            panels = save_panels(outputs, titles, path, stride, 3, (5.2, 4.2), 99.0)
            loadings = _save_loadings(eigvals, eigvecs, band_names, n_components, out_dir)
        print(f"    🖼️  {preview.name} / {panels.name} / {loadings.name}")

        report = out_dir / "pca_report.txt"
        with open(report, "w") as f:
            f.write(f"target: {target}\n")
            f.write(f"bands ({len(band_names)}): {', '.join(band_names)}\n")
            f.write(f"canvas: {n_cols} x {n_rows}\n")
            f.write(f"pixels used (all bands covered): {n_valid} ({frac * 100:.2f}% of canvas)\n\n")
            f.write("explained variance\n")
            for k in range(len(eigvals)):
                f.write(
                    f"  PC{k + 1:<3d} {ratio[k] * 100:7.3f}%   cumulative {ratio[: k + 1].sum() * 100:7.3f}%\n"
                )
            f.write("\nloadings (rows = bands, columns = PC1..PCn)\n")
            f.write(f"{'band':<14}" + "".join(f"PC{k + 1:<9d}" for k in range(n_components)) + "\n")
            for i, name in enumerate(band_names):
                f.write(
                    f"{name:<14}"
                    + "".join(f"{eigvecs[i, k]:<11.4f}" for k in range(n_components))
                    + "\n"
                )
        print(f"    📄 {report.name}")

        print(f"\n🎉 PCA 完成，耗時 {(time.perf_counter() - t0) / 60:.1f} 分")
        print(f"   成品位於 {out_dir}")
        return out_dir
    finally:
        for h in hduls + mask_hduls:
            h.close()
