"""
Stage 6alt：Spectral-Smooth NMF —— 把多波段影像盲解混成幾個「非負、可疊加」的
物理成分 (電離氣體、分子氣體、PAH 塵埃、連續譜…)。

跟 telescopes/jwst/pca.py 的關係
--------------------------------------------------------------------------
PCA (telescopes/jwst/pca.py) 解出來的主成分互相正交、允許負值，是抽象的統計軸，不是
可以直接疊加回原圖的物理量。這裡改用 NMF：嚴格非負分解 V ≈ W H，W 是
「6 個波段 × k 個成分」的物理端元光譜 (Endmember Spectra)，H 是「k 個成分 ×
N 個像素」的空間豐度圖，兩者都非負，符合輻射疊加原理。

跟純 blind NMF 不同的地方（都是跟使用者討論過的設計決定，不要在沒有共識前
擅自改掉）：

1. **不對各波段做 min-max/標準化**：物理上的「顏色」(波段間的通量比值) 是
   分辨物理成分的唯一依據，重新縮放資料會直接摧毀這個資訊。動態範圍失衡
   (F444W 可以比 F115W 亮 3000 倍) 改成放進 loss function 的加權矩陣 Q，
   不動資料本身。
2. **不用 pedestal 位移**：這批資料 (StarNet 拔星後的 05_Aligned 裁切區)
   實測嚴格非負且沒有 0/NaN (見 run_nmf 印出的檢查)，
   不需要為了湊 V≥0 而加入人工偏移量。
3. **光譜平滑用波長間距加權**：F187N→F200W 只差 0.13 μm，F200W→F335M 卻
   跨了 1.35 μm，平滑懲罰用一階導數 (ΔF/Δλ) 的離散化 Σ(ΔF)²/Δλ，等距的窄
   間距被強力拉平，間距寬的波段容許大幅跳動。
4. **成分身分用物理種子鎖定，不是用 component 索引鎖定**：NMF 的 k 個
   component 順序在數學上是任意的 (permutation ambiguity)，優化前不會知道
   哪一欄最後長成「連續譜」。所以不是「第 1 欄強平滑、第 3 欄弱平滑」這種
   硬編索引，而是先用波段比值在資料裡挑出最像某個物理身分的像素群，用它們
   的中位數 SED 當 W 的初始值，平滑權重跟著這個物理身分走，不是跟著索引走。
5. **兩階段架構**：k×N 的完整解不是一次做完的——Stage A 只在一個隨機子樣本
   上跑乘法更新 (MUR) 解出基底 W (這是 NMF 唯一沒有封閉解、要迭代的部分)；
   W 固定之後，Stage B 對全畫布逐橫帶做加權 NNLS 投影，退化成單純的凸優化，
   用同一套 MUR (只更新 H、W 不動) 求解，沿用 telescopes/jwst/pca.py 已經驗證過的串流
   掃描骨架 (_iter_chunks / _read_block / _valid_mask)。

成分配方 (recipe)
--------------------------------------------------------------------------
配方綁定手上有的波段，由呼叫端給，命令列則是一個 JSON 檔。每個成分一項：

    [{"name": "PaA_ion_gas", "kind": "ratio", "num": "F187N", "den": "F200W",
      "alpha": 0.0, "anchor": 0.3},
     {"name": "H2_gas", "kind": "ratio", "num": "F470N", "den": "F444W",
      "alpha": 0.0, "anchor": 0.3},
     {"name": "PAH_dust", "kind": "bump", "band": "F335M", "left": "F200W",
      "right": "F444W", "alpha": 0.3, "anchor": 0.1},
     {"name": "continuum", "kind": "flat", "alpha": 1.0, "anchor": 0.0}]

* kind="ratio"：用 num/den 的通量比挑種子 (窄發射線超出鄰近連續譜)。
* kind="bump"：用 band 相對於 left/right 內插連續譜的超出量挑種子。兩側的波段
  越靠近越準，F335M 用 F300M/F360M 夾比用 F200W/F444W 好。
* kind="flat"：連續譜，種子取「所有比值都落在中段」的像素裡最亮的一群。
* alpha 是這個成分的平滑權重，實際強度會再乘上 smooth_weight。PAH 給較低的值：
  3.3 μm 特徵有寬度，不是純線。
* anchor 是「別漂離種子」的權重，會再乘上 anchor_weight。L483 的 Paα 與 H2 空間
  分布高度重疊，兩個 alpha=0 的窄線成分沒有錨定時，乘法更新會把 Paα 的質量往
  比較亮的 F470N 拉走，收斂後反而在 F470N 最大。

成分身分已知的目標，改用固定光譜模型 (Toolkit/unmix.py) 比盲解混可靠：L483、
N159 與 NGC 5134 的成品都是那樣做的。

關於「哪些像素算有效」跟 PCA 完全一樣的規則 (0.0 視為無資料)，直接沿用
pca.py 的 _valid_mask，理由見那邊的說明，這裡不重複。
"""

import time
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits

from config import ROOT_DIR

# 檔案發現、波段名稱還原 (Siril R_00001 對應表)、分塊掃描、有效像素判斷都跟
# PCA 一模一樣，直接借用，不重寫一份。
from telescopes.jwst.pca import (
    _iter_chunks,
    _read_block,
    _resolve_band_names,
    _valid_mask,
    save_panels,
)
from telescopes.jwst.settings import NMF_CHUNK_ROWS, NMF_TMP_DIR

# 波段權重、逐像素權重與固定基底的投影跟固定光譜模型共用同一份。
from Toolkit.unmix import EPS, band_weights, pixel_weights, project

BASIS_NAME = "nmf_basis.npz"

# JWST 濾鏡的 pivot wavelength (μm)，只列這個計畫可能用到的 NIRCam/MIRI 濾鏡。
# 遇到表裡沒有的濾鏡會直接報錯要求手動補值，不悄悄假設或內插——波長是平滑
# 先驗的核心輸入，猜錯會讓 Δλ 加權整個失真。
FILTER_WAVELENGTHS_UM = {
    "F090W": 0.902,
    "F115W": 1.154,
    "F140M": 1.404,
    "F150W": 1.501,
    "F162M": 1.626,
    "F164N": 1.644,
    "F182M": 1.845,
    "F187N": 1.874,
    "F200W": 1.990,
    "F210M": 2.093,
    "F212N": 2.120,
    "F250M": 2.503,
    "F277W": 2.786,
    "F300M": 2.996,
    "F323N": 3.237,
    "F335M": 3.365,
    "F356W": 3.563,
    "F360M": 3.621,
    "F405N": 4.052,
    "F410M": 4.092,
    "F430M": 4.280,
    "F444W": 4.421,
    "F460M": 4.624,
    "F466N": 4.654,
    "F470N": 4.707,
    "F480M": 4.834,
    "F560W": 5.6,
    "F770W": 7.7,
    "F1000W": 10.0,
    "F1130W": 11.3,
    "F1280W": 12.8,
    "F1500W": 15.0,
    "F1800W": 18.0,
    "F2100W": 21.0,
    "F2550W": 25.5,
}


def _normalize_band_name(name: str) -> str:
    """把 Siril/MAST 常見的複合濾鏡名 (如 'F444W;F470N'，寬濾鏡+窄濾鏡的濾鏡輪
    組合) 收斂成實際限制通帶的那一個。JWST 的窄/中頻段濾鏡跟一個寬濾鏡共用
    濾鏡輪位置，檔名或 header 裡常常兩個名字一起出現，但真正決定通帶的是窄/
    中頻段那個——這裡直接挑名字裡「在波長表裡查得到」的那一段，找不到就原樣
    傳回 (讓後面缺波段的檢查去報錯，不在這裡默默吞掉問題)。
    """
    if ";" not in name:
        return name
    parts = [p.strip() for p in name.split(";")]
    hits = [p for p in parts if p in FILTER_WAVELENGTHS_UM]
    return hits[-1] if hits else name


def _band_wavelengths(band_names):
    missing = [b for b in band_names if b not in FILTER_WAVELENGTHS_UM]
    if missing:
        raise ValueError(
            f"FILTER_WAVELENGTHS_UM 裡沒有這些濾鏡的中心波長：{', '.join(missing)}。"
            "波長是光譜平滑先驗的核心輸入，不能用內插或猜的，麻煩手動補進表裡。"
        )
    return np.array([FILTER_WAVELENGTHS_UM[b] for b in band_names], dtype=np.float64)


def _spectral_laplacian(wavelengths: np.ndarray) -> np.ndarray:
    """建構波長不均勻的一階差分平滑算子 Lλ = DᵀD。

    D 的每一列對應相鄰 (依波長排序) 兩個波段的差分，除以 sqrt(Δλ)，這樣
    wᵀLλw = Σ (Δw)²/Δλ ——離散化 ∫(dw/dλ)² dλ 的正確形式 (分母只有一次方 Δλ，
    不是 (Δw/Δλ)² 那種會對窄間距波段過度懲罰的寫法)。
    """
    n = len(wavelengths)
    order = np.argsort(wavelengths)
    dlam = np.diff(wavelengths[order])
    if np.any(dlam <= 0):
        raise ValueError("有兩個波段的中心波長相同或未排序，無法建立平滑算子。")
    D = np.zeros((n - 1, n))
    for i in range(n - 1):
        w = 1.0 / np.sqrt(dlam[i])
        D[i, order[i]] = -w
        D[i, order[i + 1]] = w
    return D.T @ D


def _reservoir_sample(hduls, shape, chunk_rows, mask_hduls, n_target, rng):
    """單趟掃描、對「有效像素」做等機率的 reservoir sampling (Algorithm R)。

    比起先掃一趟數有效像素數、再掃一趟按機率抽樣，這個寫法只需要掃一次
    (省一趟 I/O)，而且每個有效像素被抽中的機率是嚴格相等的，不是分塊各自
    獨立抽樣那種近似做法。
    """
    n_bands = len(hduls)
    n_rows, _ = shape
    reservoir = np.empty((n_bands, n_target), dtype=np.float64)
    filled = 0
    seen = 0

    for y0, y1 in _iter_chunks(n_rows, chunk_rows):
        block = _read_block(hduls, y0, y1)
        valid = _valid_mask(_read_block(mask_hduls, y0, y1) if mask_hduls else block)
        if not valid.any():
            continue
        x = block[:, valid]
        m = x.shape[1]

        if filled < n_target:
            take = min(n_target - filled, m)
            reservoir[:, filled : filled + take] = x[:, :take]
            filled += take
            x = x[:, take:]
            m = x.shape[1]
            seen += take

        if m > 0:
            positions = seen + np.arange(m)  # 這批像素在整條串流裡的 0-index 位置
            seen += m
            keep_prob = n_target / (positions + 1).astype(np.float64)
            replace = rng.random(m) < keep_prob
            n_replace = int(replace.sum())
            if n_replace:
                slots = rng.integers(0, n_target, size=n_replace)
                reservoir[:, slots] = x[:, replace]

        print(
            f"    [NMF 抽樣] {y1}/{n_rows} 列，已見有效像素 {seen:,}，"
            f"reservoir 填滿 {filled:,}/{n_target:,}",
            flush=True,
        )

    if filled == 0:
        raise ValueError("掃完全部橫帶都沒有任何有效像素，無法抽樣。")
    return reservoir if seen >= n_target else reservoir[:, :filled]


def _seed_components(
    vsub,
    band_names,
    wavelengths,
    recipe,
    top_frac=0.002,
    min_top=30,
    pixel_energy=None,
    energy_pct=95.0,
):
    """從子樣本裡用物理比值挑種子像素，回傳初始 W0 與診斷文字。"""
    idx = {b: i for i, b in enumerate(band_names)}
    n_bands, n = vsub.shape
    k = len(recipe)

    ratios = {}
    for comp in recipe:
        if comp["kind"] == "ratio":
            num, den = idx[comp["num"]], idx[comp["den"]]
            ratios[comp["name"]] = vsub[num] / np.clip(vsub[den], EPS, None)
        elif comp["kind"] == "bump":
            b_i, l_i, r_i = idx[comp["band"]], idx[comp["left"]], idx[comp["right"]]
            lam_b, lam_l, lam_r = wavelengths[b_i], wavelengths[l_i], wavelengths[r_i]
            t = (lam_b - lam_l) / (lam_r - lam_l)
            cont = vsub[l_i] * (1 - t) + vsub[r_i] * t
            ratios[comp["name"]] = vsub[b_i] / np.clip(cont, EPS, None)

    # 「平坦池」：每個窄特徵比值都落在 20–80 百分位中段的像素，拿來當連續譜候選。
    flat_mask = np.ones(n, dtype=bool)
    for r in ratios.values():
        lo, hi = np.percentile(r, [20.0, 80.0])
        flat_mask &= (r >= lo) & (r <= hi)
    if pixel_energy is not None:
        # 再排掉極端亮的像素 (例如深埋的原恆星本身)，不然「平坦池裡最亮的」
        # 這個規則會直接選中它——它確實在比值上不算窄頻過剩，但它是全圖數一
        # 數二亮的離群點，種出來的連續譜會是那顆星的 SED，不是典型瀰漫連續譜。
        flat_mask &= pixel_energy <= np.percentile(pixel_energy, energy_pct)

    W0 = np.zeros((n_bands, k), dtype=np.float64)
    labels = []
    report = []
    for j, comp in enumerate(recipe):
        labels.append(comp["name"])
        if comp["kind"] in ("ratio", "bump"):
            r = ratios[comp["name"]]
            n_top = max(min_top, int(round(n * top_frac)))
            top = np.argpartition(r, -n_top)[-n_top:]
            W0[:, j] = np.median(vsub[:, top], axis=1)
            tag = comp.get("num") or comp.get("band")
            report.append(
                f"  {comp['name']:<14s} 取 {tag} 比值前 {n_top} 個像素 "
                f"(比值中位數 {np.median(r[top]):.3g})"
            )
        else:  # flat / continuum
            pool = vsub[:, flat_mask]
            if pool.shape[1] < min_top:
                raise ValueError(
                    f"『無窄頻過剩』的候選像素只有 {pool.shape[1]} 個，不夠給 "
                    f"{comp['name']} 當種子。可能是 recipe 的比值門檻太嚴，或這批"
                    "資料本身窄波段訊號覆蓋了大部分視野。"
                )
            total = pool.sum(axis=0)
            n_top = max(min_top, int(round(pool.shape[1] * 0.05)))
            top = np.argpartition(total, -n_top)[-n_top:]
            W0[:, j] = np.median(pool[:, top], axis=1)
            report.append(
                f"  {comp['name']:<14s} 取『平坦池』最亮的 {n_top} 個像素 "
                f"(候選池共 {pool.shape[1]:,} 像素)"
            )
    return W0, labels, report


def _fit_basis(V, W0, M, Q, L, alpha, anchor, n_iter=400, tol=1e-6, check_every=20, floor=1e-9):
    """Stage A：在子樣本 V 上交替更新 W、H，解出物理端元基底。

    M 是逐 (波段, 像素) 的完整權重矩陣 (B×N)，不是單純的逐波段 Q——這裡疊了
    一層 per-pixel 的軟性上限。原因是實測發現只做 per-band 加權還不夠：像
    L483 這批資料，F444W/F470N 裡有一小撮像素 (深埋的原恆星本身) 亮度比中位
    數高三千倍以上，平方誤差 loss 裡這幾個像素的貢獻直接輾壓其餘幾十萬個
    典型像素，逼著所有 component 都去擬合這幾個離群點，其餘像素的擬合品質
    變得無關緊要 (第一版沒加這層時，PaA/連續譜兩個 component 在短波段全部
    塌縮到 1e-50 量級，就是這個原因)。Stage B 每個像素各自獨立求解，不會有
    這種互相搶奪 loss 份額的問題，所以那邊維持單純的 per-band Q，只有共用同
    一個 loss 的 Stage A 才需要這層保險。

    W 的更新式把 Lλ 拆成正負兩部分 (Lλ 半正定但逐元素有正有負，直接放進乘法
    更新的分子/分母會破壞非負性保證)，這是 graph-regularized NMF 的標準寫法
    (Cai et al. 2011)，這裡把「圖」換成波長軸上的一階差分圖。

    anchor 是「別漂離種子」的錨定懲罰 0.5·Σ_k anchor_k·n·Σ_b Q_b(W[b,k]-W0[b,k])²
    (乘上 n 是為了讓這項跟資料項同一個量級——資料項的梯度天生跟像素數 n 成
    正比，錨定項只看 6 個波段，不乘 n 的話形同虛設)。實測需要這項：即使種子
    已經鎖定物理身分，Paα 跟 H2 這兩個 alpha=0 的窄線 component 在沒有錨定
    時，MUR 仍會把 Paα 的質量往 F470N 拉走 (那邊的像素普遍比較亮、loss 降得
    快)，收斂完反而 F470N 比 F187N 還大——種子的身分沒有撐到收斂為止。

    floor 是乘法更新「卡死在零」問題的保險絲：一旦某個元素被推到接近 0，
    乘法更新 (x *= 比值) 之後再也拉不回來，不管後續資料多支持它該非零。每輪
    更新後把 W、H 夾在這個下限之上，讓演算法永遠有機會修正早期的錯誤判斷。
    """
    W = W0.copy()
    k, n = W0.shape[1], V.shape[1]
    H = np.full((k, n), 1e-3, dtype=np.float64)
    L_pos, L_neg = np.clip(L, 0.0, None), np.clip(-L, 0.0, None)
    # alpha 跟 anchor 都只加總 6 個波段，資料項卻加總 n (~30 萬) 個像素——不乘
    # n 的話這兩項在數值上形同不存在 (實測過：alpha=1.0 的連續譜 component
    # 完全沒被拉住，短波段照樣塌縮到 0，因為平滑懲罰比資料項的 loss 小了快
    # 6 個數量級)。乘 n 讓兩者跟資料項站在同一個量級，--smooth-weight /
    # --anchor-weight 才是使用者真正在調的「相對強度」。
    alpha_eff = np.asarray(alpha, dtype=np.float64) * n
    anchor_eff = np.asarray(anchor, dtype=np.float64) * n
    MV = M * V

    prev_loss, history = None, []
    for it in range(1, n_iter + 1):
        WH = W @ H
        H *= (W.T @ MV) / (W.T @ (M * WH) + EPS)
        np.maximum(H, floor, out=H)

        WH = W @ H
        anchor_pull = anchor_eff[None, :] * Q[:, None]
        numer_W = MV @ H.T + (L_neg @ W) * alpha_eff[None, :] + anchor_pull * W0
        denom_W = (M * WH) @ H.T + (L_pos @ W) * alpha_eff[None, :] + anchor_pull * W
        W *= numer_W / (denom_W + EPS)
        np.maximum(W, floor, out=W)

        if it % check_every == 0 or it == n_iter:
            R = V - W @ H
            data_term = 0.5 * np.sum(M * R**2)
            reg_term = 0.5 * sum(alpha_eff[kk] * float(W[:, kk] @ L @ W[:, kk]) for kk in range(k))
            anchor_term = 0.5 * float(np.sum(anchor_pull * (W - W0) ** 2))
            loss = data_term + reg_term + anchor_term
            history.append((it, loss))
            print(f"    [NMF Stage A] 第 {it}/{n_iter} 輪，loss={loss:.6e}", flush=True)
            if prev_loss is not None and abs(prev_loss - loss) < tol * abs(prev_loss):
                print(f"    ✅ loss 相對變化 < {tol:g}，提前收斂")
                break
            prev_loss = loss
    return W, H, history


def _check_seed_survival(W, band_names, wavelengths, recipe):
    """收斂後檢查每個 component 是否還長得像它被種下去時的物理身分。

    NMF 沒有唯一解保證，就算有種子跟平滑先驗，優化過程理論上仍可能讓某個
    component 漂移走。這裡只是印出來給人看，不是自動判定失敗——真的漂移了
    通常肉眼就能從比值異常或預覽圖看出來。
    """
    idx = {b: i for i, b in enumerate(band_names)}
    cont_j = next((j for j, c in enumerate(recipe) if c["kind"] == "flat"), None)
    lines = []
    for j, comp in enumerate(recipe):
        if comp["kind"] == "ratio":
            num, den = idx[comp["num"]], idx[comp["den"]]
            r = W[num, j] / max(W[den, j], EPS)
            base = W[num, cont_j] / max(W[den, cont_j], EPS) if cont_j is not None else None
            extra = f"，連續譜同比值 {base:.3g}" if base is not None else ""
            lines.append(f"  {comp['name']:<14s} {comp['num']}/{comp['den']} = {r:.3g}{extra}")
        elif comp["kind"] == "bump":
            b_i, l_i, r_i = idx[comp["band"]], idx[comp["left"]], idx[comp["right"]]
            lam_b, lam_l, lam_r = wavelengths[b_i], wavelengths[l_i], wavelengths[r_i]
            t = (lam_b - lam_l) / (lam_r - lam_l)
            cont = W[l_i, j] * (1 - t) + W[r_i, j] * t
            r = W[b_i, j] / max(cont, EPS)
            lines.append(f"  {comp['name']:<14s} {comp['band']}/內插連續譜 = {r:.3g}")
        else:
            lines.append(f"  {comp['name']:<14s} (連續譜，無比值可檢查)")
    return lines


def _save_rgb(outputs, labels, out_dir: Path, rgb_labels, stride: int = 4):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_label = dict(zip(labels, outputs))
    planes = [
        np.asarray(by_label[name][::stride, ::stride], dtype=np.float32) for name in rgb_labels
    ]
    rgb = np.zeros(planes[0].shape + (3,), dtype=np.float32)
    for i, plane in enumerate(planes):
        finite = np.isfinite(plane)
        if not finite.any():
            continue
        lo, hi = np.percentile(plane[finite], [1.0, 99.5])
        rgb[..., i] = np.where(finite, np.clip((plane - lo) / max(hi - lo, EPS), 0.0, 1.0), 0.0)
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(rgb, origin="lower")
    ax.set_title(f"R={rgb_labels[0]}  G={rgb_labels[1]}  B={rgb_labels[2]}")
    ax.set_xlabel(f"x / {stride} px")
    ax.set_ylabel(f"y / {stride} px")
    fig.tight_layout()
    path = out_dir / "nmf_rgb_preview.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def run_nmf(
    target: str,
    recipe=None,
    n_sub: int = 300_000,
    smooth_weight: float = 1.0,
    anchor_weight: float = 1.0,
    rel_floor: float = 0.08,
    chunk_rows: int = None,
    input_dir=None,
    pattern: str = "*.fits",
    out_dir=None,
    mask_pattern: str = None,
    fit_iters: int = 400,
    project_iters: int = 150,
    seed: int = 0,
    rgb: tuple = None,
    project_with: str = None,
    bands=None,
    exclude=None,
    fit_only: bool = False,
    standardize_bands: bool = False,
):
    """
    target/input_dir/pattern/out_dir/mask_pattern 的意義跟 telescopes/jwst/pca.py 的
    run_pca 完全一樣 (input_dir 留空找 05_Aligned，可給絕對路徑或相對 target
    的名稱)，這裡不重複說明。

    recipe 是成分配方 (格式見檔案開頭)，只有 project_with 時可以省略。n_sub 是 Stage A 子樣本大小，smooth_weight 是全域平滑強度倍率
    (乘在每個 component 自己的 alpha 上)。

    project_with：沿用既有的 nmf_basis.npz，跳過 Stage A (不重新抽樣/種子/
    訓練)，直接對這次的輸入做 Stage B 投影。用途跟 telescopes/jwst/pca.py 的
    --project-with 一樣，但原因不完全一樣——PCA 那邊需要另外一個 --additive
    (不置中) 模式，把星點層跟星雲層的分數分開投影再相加，因為 PCA 的投影是
    「減平均、除標準差」的線性映射，一旦置中，(星雲+星點) 的分數就不等於
    「星雲分數 + 星點分數」，必須靠不置中的可加模式繞過去。

    NMF 沒有這個問題，但有另一個問題：NNLS 因為非負限制，本質上是分段線性
    (不是純線性)，「星雲層投影 + 星點層投影」不保證等於「(星雲+星點) 一次投
    影」——只要限制式在其中一層生效 (某個 component 該是負的、被夾到 0)，兩
    種做法就會兜不起來。所以 NMF 這邊不提供、也不該提供逐層相加的模式；正確
    做法是單一一次投影：Stage A 用無星圖 (starless) 訓練出 W/Q (避免星點的
    黑體連續譜污染到氣體/塵埃端元的形狀)，Stage B 則直接餵含星圖 (cropped，
    不是 starless_cropped) 進去做同一組加權 NNLS——含星圖裡星點本身的寬頻
    連續譜會被歸到 continuum 這個 component，不需要另外處理。用法：

        # 第一輪：在無星圖上訓練 + 投影，得到 nmf_basis.npz
        run_nmf(..., input_dir="Work", pattern="starless_cropped_R_*.fits")
        # 第二輪：沿用同一組基底，改餵含星圖，星點會落進 continuum
        run_nmf(..., input_dir="Work", pattern="cropped_R_*.fits",
                project_with="06_NMF", out_dir="06_NMF_with_stars")
    """
    if not recipe and not project_with:
        raise ValueError("沒有成分配方：請給 recipe，或用 project_with 沿用既有基底。")
    if fit_only and project_with:
        raise ValueError("--fit-only 不能與 --project-with 同時使用。")
    chunk_rows = chunk_rows or NMF_CHUNK_ROWS
    base = Path(ROOT_DIR) / target
    rng = np.random.default_rng(seed)

    if input_dir is None:
        in_dir, pattern = base / "05_Aligned", "aligned_*.fits"
    else:
        in_dir = Path(input_dir)
        if not in_dir.is_absolute():
            in_dir = base / in_dir
    if not in_dir.is_dir():
        raise FileNotFoundError(f"找不到輸入目錄 {in_dir}")

    import glob

    files = sorted(glob.glob(str(in_dir / pattern)))
    if not files:
        raise FileNotFoundError(f"{in_dir} 裡沒有符合 {pattern} 的檔案。")
    band_names = [_normalize_band_name(n) for n in _resolve_band_names(files, in_dir)]

    # 波段白/黑名單 (跟 telescopes/jwst/pca.py 的 run_pca 同樣的機制)。recipe 只決定挑哪些
    # 像素當種子，實際的 V≈WH 分解會吃進所有載入的波段，所以要真正拿掉某個波段
    # (例如 --exclude F1000W 跳過 MIRI) 必須在載入層就篩掉，不能只靠 recipe 不提它。
    # 篩選用「正規化後的波段名」比對，跟 recipe 裡寫的名字一致。
    if bands or exclude:
        keep = [
            i
            for i, n in enumerate(band_names)
            if (not bands or n in bands) and n not in (exclude or [])
        ]
        dropped = [band_names[i] for i in range(len(band_names)) if i not in set(keep)]
        if not keep:
            raise ValueError(f"篩選後沒有剩下任何波段。可用的是：{', '.join(band_names)}")
        if dropped:
            print(f"🚫 排除 {len(dropped)} 個波段: {', '.join(dropped)}")
        files = [files[i] for i in keep]
        band_names = [band_names[i] for i in keep]

    basis = None
    if project_with:
        bpath = Path(project_with)
        if not bpath.is_absolute():
            bpath = base / bpath
        if bpath.is_dir():
            bpath = bpath / BASIS_NAME
        basis = np.load(bpath, allow_pickle=True)
        saved_bands = [str(b) for b in basis["bands"]]
        if saved_bands != band_names:
            raise ValueError(
                "基底的波段跟這次的輸入不一致，沒辦法沿用。\n"
                f"  基底: {', '.join(saved_bands)}\n"
                f"  輸入: {', '.join(band_names)}"
            )
        wavelengths = basis["wavelengths"]
    else:
        needed = set()
        for comp in recipe:
            needed.update(
                v for k, v in comp.items() if k in ("num", "den", "band", "left", "right")
            )
        missing = needed - set(band_names)
        if missing:
            raise ValueError(
                f"recipe 需要的波段沒有出現在輸入檔案裡：{', '.join(sorted(missing))}\n"
                f"可用的波段：{', '.join(band_names)}"
            )
        wavelengths = _band_wavelengths(band_names)

    out_dir = Path(out_dir) if out_dir else base / "06_NMF"
    if not out_dir.is_absolute():
        out_dir = base / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"🎯 目標: {target}")
    print(f"📂 輸入: {in_dir}  (樣式 {pattern})")
    print(
        f"📦 {len(files)} 個波段: {', '.join(band_names)}  "
        f"(λ = {', '.join(f'{w:.3f}' for w in wavelengths)} μm)"
    )

    mask_files = []
    if mask_pattern:
        candidates = sorted(glob.glob(str(in_dir / mask_pattern)))
        if not candidates:
            raise FileNotFoundError(f"{in_dir} 裡沒有符合遮罩樣式 {mask_pattern} 的檔案。")
        by_band = dict(
            zip(
                [_normalize_band_name(n) for n in _resolve_band_names(candidates, in_dir)],
                candidates,
            )
        )
        missing_m = [n for n in band_names if n not in by_band]
        if missing_m:
            raise FileNotFoundError(f"遮罩檔缺少這些波段：{', '.join(missing_m)}")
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
            f"📏 畫布 {n_cols} x {n_rows}（{n_rows * n_cols / 1e6:.1f} Mpix），"
            f"每次處理 {chunk_rows} 列"
        )

        t0 = time.perf_counter()

        if project_with:
            print(f"\n♻️  沿用既有基底: {bpath}")
            W = np.asarray(basis["W"], dtype=np.float64)
            Q = np.asarray(basis["Q"], dtype=np.float64)
            sigma = np.asarray(basis["sigma"], dtype=np.float64)
            labels = [str(l) for l in basis["labels"]]
            alpha = np.asarray(basis["alpha"], dtype=np.float64)
            n_got = int(basis["n_sub"])
            seed_report = [f"  (沿用 {bpath} 的基底，本次沒有重新抽樣/種子/訓練)"]
            history = []
            print("    " + seed_report[0].strip())
            print(
                "    這次輸入的資料 (可能含星點) 只會經過 Stage B 的加權 NNLS 投影，"
                "端元 W 跟波段權重 Q 完全沿用訓練時 (通常是無星圖) 的結果。"
            )
        else:
            print(f"\n🔍 Stage A 前置：抽樣 {n_sub:,} 個有效像素...")
            vsub = _reservoir_sample(hduls, shape, chunk_rows, mask_hduls or None, n_sub, rng)
            n_got = vsub.shape[1]
            if n_got < n_sub:
                print(f"    ⚠️ 有效像素只有 {n_got:,} 個，少於要求的 {n_sub:,}，全部拿來用")

            neg = int(np.sum(vsub < 0))
            print(f"    非負性檢查：子樣本裡 {neg} 個負值" + ("  ✅" if neg == 0 else "  ⚠️ 非零！"))
            if neg > 0:
                print(
                    "    ⚠️ 前提『V ≥ 0 嚴格成立』不成立，這個版本沒有 pedestal 可以救，"
                    "NNLS 會把負值那幾個波段的貢獻直接截在 0，等於資訊被丟棄。"
                    "建議查一下這些負值像素的來源，或重新加回 pedestal。"
                )

            Q, sigma = band_weights(vsub)
            print("    波段加權 (w ∝ 1/σ²，已正規化平均為 1，只用來抓背景雜訊水準)：")
            for b, s, w in zip(band_names, sigma, Q):
                print(f"      {b:<8s} σ≈{s:.3g}   w={w:.3g}")

            # 逐像素逐波段的相對誤差權重 (見 Toolkit/unmix.py 的 pixel_weights)——
            # 同一個像素裡波段亮度可以差到二十幾倍 (典型外流腔壁) 到三千倍以上
            # (深埋原恆星)，只有固定的 per-band Q 沒辦法公平比較，會讓 loss 被
            # 亮的那一兩個波段獨吞。這是取代第一版「全域像素亮度封頂」補丁的
            # 正式做法，Stage A/B 用同一套公式。
            M = pixel_weights(vsub, sigma, rel_floor)
            pixel_energy = np.sqrt(np.sum((Q[:, None] * vsub**2), axis=0))
            print(
                f"    相對誤差下限 rel_floor={rel_floor:.2g} "
                f"(每個波段的有效誤差至少是該像素該波段亮度的 {rel_floor * 100:.0f}%)"
            )

            L = _spectral_laplacian(wavelengths)

            W0, labels, seed_report = _seed_components(
                vsub, band_names, wavelengths, recipe, pixel_energy=pixel_energy
            )
            print("\n🌱 物理端元種子：")
            for line in seed_report:
                print(line)

            alpha = np.array([c["alpha"] for c in recipe], dtype=np.float64) * smooth_weight
            print(
                f"\n⚙️  平滑權重 (alpha × smooth_weight={smooth_weight}): "
                + ", ".join(f"{n}={a:.3g}" for n, a in zip(labels, alpha))
            )

            anchor = (
                np.array([c.get("anchor", 0.0) for c in recipe], dtype=np.float64) * anchor_weight
            )
            print(
                f"⚙️  錨定權重 (anchor × anchor_weight={anchor_weight}): "
                + ", ".join(f"{n}={a:.3g}" for n, a in zip(labels, anchor))
            )

            if standardize_bands:
                # 只用正比例尺，不減均值：NMF 必須保有非負性。種子仍在原始波段單位
                # 中挑選；擬合時每個波段的第 90 百分位約為 1，避免 Siril 的 1/65535
                # 數值尺度讓 W 的固定絕對下限、光譜平滑與錨定項失去意義。
                band_scales = np.percentile(vsub, 90.0, axis=1)
                if not np.all(np.isfinite(band_scales) & (band_scales > 0)):
                    raise ValueError("無法從子樣本估計正的波段標準化尺度。")
                reference_scale = float(np.median(band_scales))
                S = band_scales[:, None]
                vfit, W0_fit = vsub / S, W0 / S
                sigma_fit = sigma / band_scales
                M_fit = pixel_weights(vfit, sigma_fit, rel_floor)
                # 在標準化座標中寫出『原始物理光譜 / 共同參考尺度』的懲罰，
                # 不對人為的逐波段標準化光譜施加平滑。
                L_fit = L * (S * band_scales[None, :]) / reference_scale**2
                Q_anchor = Q * (band_scales / reference_scale) ** 2
                print("\n📐 波段第 90 百分位正比例標準化（種子與最後 W 保留原始波段比值）：")
                for b, scale in zip(band_names, band_scales):
                    print(f"      {b:<8s} scale={scale:.6g}")
                print(f"      光譜正則化共同參考尺度={reference_scale:.6g}")
            else:
                band_scales = np.ones(len(band_names), dtype=np.float64)
                reference_scale = 1.0
                vfit, W0_fit, M_fit, L_fit, Q_anchor = vsub, W0, M, L, Q

            print(f"\n🧮 Stage A：在 {n_got:,} 個像素的子樣本上解基底 W (最多 {fit_iters} 輪)...")
            W_fit, H_sub, history = _fit_basis(
                vfit, W0_fit, M_fit, Q_anchor, L_fit, alpha, anchor, n_iter=fit_iters
            )
            W = W_fit * band_scales[:, None]

            print("\n🔎 收斂後檢查各成分是否還保留種子時的物理身分：")
            for line in _check_seed_survival(W, band_names, wavelengths, recipe):
                print(line)

            np.savez(
                out_dir / BASIS_NAME,
                W=W,
                Q=Q,
                sigma=sigma,
                wavelengths=wavelengths,
                bands=np.array(band_names),
                labels=np.array(labels),
                alpha=alpha,
                n_sub=n_got,
                band_scales=band_scales,
                reference_scale=reference_scale,
            )
            print(f"    🧬 {BASIS_NAME}")

            if fit_only:
                report = out_dir / "nmf_training_report.txt"
                with open(report, "w") as f:
                    f.write(f"target: {target}\ninput: {in_dir}  ({pattern})\n")
                    f.write(f"bands ({len(band_names)}): {', '.join(band_names)}\n")
                    f.write(f"subsample size: {n_got}\n")
                    f.write(f"rel_floor: {rel_floor}\n")
                    f.write(f"smooth_weight: {smooth_weight}\nanchor_weight: {anchor_weight}\n\n")
                    f.write(f"standardize_bands: {standardize_bands}\n")
                    f.write(f"reference_scale: {reference_scale:.8g}\n")
                    f.write(
                        "band_scales: "
                        + ", ".join(f"{b}={s:.8g}" for b, s in zip(band_names, band_scales))
                        + "\n\n"
                    )
                    f.write("seeds:\n" + "\n".join(seed_report) + "\n\n")
                    f.write("seed-survival check after convergence:\n")
                    f.write(
                        "\n".join(_check_seed_survival(W, band_names, wavelengths, recipe)) + "\n\n"
                    )
                    f.write("endmember matrix W (rows=bands, columns=components)\n")
                    f.write(f"{'band':<10}" + "".join(f"{n:<16s}" for n in labels) + "\n")
                    for i, bname in enumerate(band_names):
                        f.write(
                            f"{bname:<10}"
                            + "".join(f"{W[i, j]:<16.4e}" for j in range(len(labels)))
                            + "\n"
                        )
                    f.write("\nfit loss history (iteration, loss)\n")
                    for it, loss in history:
                        f.write(f"  {it:5d}  {loss:.6e}\n")
                print(f"    📄 {report.name}（只訓練基底，沒有投影全畫布）")
                return out_dir

        k = W.shape[1]
        NMF_TMP_DIR.mkdir(parents=True, exist_ok=True)
        outputs = [
            np.memmap(NMF_TMP_DIR / f"comp{j + 1}.dat", dtype=np.float32, mode="w+", shape=shape)
            for j in range(k)
        ]

        print(f"\n🎨 Stage B：串流投影全畫布 (逐 {chunk_rows} 列)...")
        n_valid_total = 0
        for y0, y1 in _iter_chunks(n_rows, chunk_rows):
            block = _read_block(hduls, y0, y1)
            valid = _valid_mask(_read_block(mask_hduls, y0, y1) if mask_hduls else block)
            for out in outputs:
                out[y0:y1, :] = np.nan
            if valid.any():
                v = block[:, valid]
                m = pixel_weights(v, sigma, rel_floor)
                h = project(v, W, m, n_iter=project_iters)
                for j, out in enumerate(outputs):
                    plane = out[y0:y1, :]
                    plane[valid] = h[j].astype(np.float32)
                    out[y0:y1, :] = plane
                n_valid_total += int(valid.sum())
            print(f"    [NMF Stage B] {y1}/{n_rows} 列，累計有效像素 {n_valid_total:,}", flush=True)

        for out in outputs:
            out.flush()

        header = fits.getheader(files[0])
        paths = []
        for j, name in enumerate(labels):
            hdr = header.copy()
            hdr["NMFCOMP"] = (name, "NMF component name")
            hdr["NMFALPH"] = (float(alpha[j]), "spectral-smoothness weight used")
            hdr["NMFNPIX"] = (int(n_valid_total), "pixels used in the projection")
            if project_with:
                hdr["NMFBASIS"] = (str(bpath), "reused basis (W/Q trained elsewhere)")
            for i, bname in enumerate(band_names):
                hdr[f"NMFW{i:02d}"] = (float(W[i, j]), f"endmember loading of {bname}")
            plane = np.asarray(outputs[j])
            path = out_dir / f"nmf_{name}.fits"
            fits.writeto(path, plane.astype(np.float32, copy=False), hdr, overwrite=True)
            paths.append(path)
            print(f"    💾 {path.name}")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            panels = save_panels(
                outputs, labels, out_dir / "nmf_components.png", 4, 2, (6.0, 5.0), 99.5
            )
            rgb_path = None
            if rgb is None and k >= 3:
                rgb = tuple(labels[i] for i in range(3))
            if rgb:
                rgb_path = _save_rgb(outputs, labels, out_dir, rgb)
        print(f"    🖼️  {panels.name}" + (f" / {rgb_path.name}" if rgb_path else ""))

        report = out_dir / "nmf_report.txt"
        with open(report, "w") as f:
            f.write(f"target: {target}\n")
            f.write(f"bands ({len(band_names)}): {', '.join(band_names)}\n")
            f.write(f"wavelengths (um): {', '.join(f'{w:.3f}' for w in wavelengths)}\n")
            f.write(f"canvas: {n_cols} x {n_rows}\n")
            f.write(
                f"pixels used: {n_valid_total} ({n_valid_total / (n_rows * n_cols) * 100:.2f}% of canvas)\n"
            )
            f.write(f"subsample size: {n_got}\n\n")
            if project_with:
                f.write(f"basis reused from: {bpath}\n")
            f.write("seeds:\n")
            for line in seed_report:
                f.write(line + "\n")
            if not project_with:
                f.write("\nseed-survival check after convergence:\n")
                for line in _check_seed_survival(W, band_names, wavelengths, recipe):
                    f.write(line + "\n")
            f.write("\nendmember matrix W (rows=bands, columns=components)\n")
            f.write(f"{'band':<10}" + "".join(f"{n:<16s}" for n in labels) + "\n")
            for i, bname in enumerate(band_names):
                f.write(f"{bname:<10}" + "".join(f"{W[i, j]:<16.4e}" for j in range(k)) + "\n")
            if history:
                f.write("\nfit loss history (iteration, loss)\n")
                for it, loss in history:
                    f.write(f"  {it:5d}  {loss:.6e}\n")
        print(f"    📄 {report.name}")

        print(f"\n🎉 NMF 完成，耗時 {(time.perf_counter() - t0) / 60:.1f} 分")
        print(f"   成品位於 {out_dir}")
        return out_dir
    finally:
        for h in hduls + mask_hduls:
            h.close()
