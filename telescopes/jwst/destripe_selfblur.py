"""
Stage 3.5：self-blur 去條紋。
以下逐列方法用於 NIRCam。MIRI 預設跳過，選用 columns 時改用 miri_selfblur.py。

── 為什麼是這個做法 ─────────────────────────────────────────────

Stage-1 的逐列 destriping (image1overf 手工版) 對延展發射會過扣星雲
(STScI 自己記的已知侷限「fuller fields are left oversubtracted」)。
「反投影 mosaic 當模型相減」則對不齊單張切片 (PSF 變寬 + 配準誤差)，殘差被
mismatch 主導、幾乎沒用。

self-blur 換個角度：真實場景是平滑的，1/f 是逐列的加性條紋。所以直接用
「切片自己的 2D 高斯模糊」當平滑場景模型 —— 它跟切片完美同解析度、零 mismatch，
又天生雙邊 (亮星雲、暗雲都會跟)。

  residual = 切片 − blur(切片)      # 露出高頻 1/f (+殘星)
  offset[列] = median(residual[列])  # 全寬逐列, 只吃「沿列不變」的成分 = 1/f
  切片[列] -= offset[列]             # 只扣條紋; 場景/低頻/pedestal 全留

SIGMA 是「條紋寬度的截止」：比它窄的條紋進 residual 被扣掉，比它寬的被 blur
跟著跑、留下。太大會開始把 ~同尺度的星雲糊進 bg → 逐列中位數吃到星雲。實測
σ64 收 83% 又幾乎不吃。~500px 的殘留寬起伏是 1/f 與星雲尺度重疊的根本極限。

── 為什麼全寬 (拼回 4 個 amp) ───────────────────────────────────

逐 amp 各自算 offset，在星雲/天空交界會因「差別性吃星雲」跳出 amp 邊界接縫
(官方也警告 channel-based 對延展發射不好)。全寬用整列 2048 的天空估共模就沒有
這個接縫。所以先把一個 detector 的 4 個 amp 拼回 2048 寬、做完再拆回。
"""

import glob
import re
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.stats import SigmaClip
from scipy.ndimage import gaussian_filter

from config import ROOT_DIR
from telescopes.jwst.miri_selfblur import MIRI_SIGMA, miri_offsets
from telescopes.jwst.mosaic import _custom_median_coadd
from telescopes.jwst.selection import Selection, for_target, stack_inputs
from telescopes.jwst.settings import SELFBLUR_MIN_ROW_PIX, SELFBLUR_SIGMA


def _nan_aware_blur(img, mask, sigma):
    """遮掉 mask 後做 nan-aware 高斯模糊 (被遮處用鄰近有效值填)。"""
    good = (~mask) & np.isfinite(img)
    num = gaussian_filter(np.where(good, img, 0.0).astype(np.float32), sigma, mode="nearest")
    den = gaussian_filter(good.astype(np.float32), sigma, mode="nearest")
    return num / np.where(den > 1e-6, den, np.nan)


def _selfblur_offsets(full, bad, sigma, min_pix):
    """對整張算 self-blur 的逐列 offset。回傳 (offset 陣列,)。"""
    bg = _nan_aware_blur(full, bad, sigma)
    residual = full - bg
    ny = full.shape[0]
    off = np.full(ny, np.nan)
    for r in range(ny):
        v = residual[r][~bad[r]]
        v = v[np.isfinite(v)]
        if v.size >= min_pix:
            off[r] = np.median(v)
    valid = np.isfinite(off)
    if valid.sum() > 10:
        idx = np.arange(ny)
        return np.interp(idx, idx[valid], off[valid])
    return np.zeros(ny)  # 整片幾乎沒天空 -> 不修 (交給別層)


def _process_detector(amp_paths: dict, sigma, min_pix):
    """把一個 detector 的多個 amp 拼回整張、self-blur、拆回寫入 (in place)。"""
    idxs = sorted(amp_paths)
    arrs = {}
    completed = []
    for i in idxs:
        with fits.open(amp_paths[i]) as h:
            arrs[i] = h[1].data.astype(np.float32)
            completed.append(bool(h[1].header.get("SBLUR", False)))
    if all(completed):
        return False
    if any(completed):
        raise RuntimeError(
            "同一 detector 群組只有部分切片帶 SBLUR 完成標記；"
            "無法安全判斷哪些資料已被修改，拒絕重複校正"
        )
    w = arrs[idxs[0]].shape[1]
    ny = arrs[idxs[0]].shape[0]
    full = np.concatenate([arrs[i] for i in idxs], axis=1)  # 2048 寬 (或 MIRI 單片)
    star = SigmaClip(sigma=3.0)(full).mask
    bad = star | ~np.isfinite(full)
    off = _selfblur_offsets(full, bad, sigma, min_pix)
    full = full - off[:, None]
    # 拆回寫入
    for k, i in enumerate(idxs):
        with fits.open(amp_paths[i], mode="update") as h:
            h[1].data = full[:, k * w : (k + 1) * w].astype(h[1].data.dtype)
            h[1].header["SBLUR"] = (True, "self-blur row correction complete")
            h[1].header["SBSIGMA"] = (float(sigma), "self-blur Gaussian sigma (pixel)")
            h.flush()
    return True


def _process_miri(path):
    """Refine one MIR_IMAGE detector without borrowing the NIRCam row model."""
    with fits.open(path, mode="update") as h:
        if h[0].header.get("EXP_TYPE") != "MIR_IMAGE":
            raise ValueError(f"Expected a MIR_IMAGE exposure: {path}")
        sci = h["SCI"]
        if sci.header.get("SBLUR"):
            if sci.header.get("SBAXIS") != "COLUMN":
                raise ValueError(
                    "Previous row processing detected. Use fresh registered exposures."
                )
            return False
        if h[0].header.get("DESTRIPE"):
            raise ValueError("Stage 1 row subtraction detected. Reprocess from UNCAL first.")
        bad = (h["DQ"].data != 0) | ~np.isfinite(sci.data)
        offset, score = miri_offsets(sci.data, bad)
        np.subtract(sci.data, offset[None, :], where=~bad, out=sci.data)
        sci.header["SBLUR"] = (True, "MIRI column assessment complete")
        sci.header["SBAXIS"] = "COLUMN"
        sci.header["SBSIGMA"] = MIRI_SIGMA
        sci.header["SBCORR"] = (score, "Split detector correlation")
        sci.header["SBAPPLY"] = (bool(np.any(offset)), "Nonzero column correction")
    return True


def run_selfblur_refine(target: str, task: dict, rules: Selection | None = None):
    """
    Stage 3.5 總管：對 Stage 3 產出的 tweakreg 切片套 self-blur 去條紋、重疊。
    直接覆寫 04_stage3 的切片與疊合成品。

    rules 是挑檔規則，不給就依 target 去找 (見 telescopes/jwst/selection.py)。
    """
    filt = task.get("filter", "Unknown")
    miri = str(task.get("instrument", "")).upper().split("/")[0] == "MIRI"
    if miri:
        mode = task.get("miri_selfblur", "off")
        if mode == "off":
            print("    MIRI self-blur 未啟用，保留 Stage 3 原始疊圖。")
            return False
        if mode != "columns":
            raise ValueError(f"Unknown MIRI self-blur mode: {mode}")
    s3_dir = Path(ROOT_DIR) / target / filt / "04_stage3"
    coadd_path = str(s3_dir / f"{target}_{filt}_final_i2d.fits")

    slices = sorted(glob.glob(str(s3_dir / "*_tweakreg.fits")))
    if not slices:
        print(f"    ⏭️ {s3_dir} 找不到 _tweakreg.fits，跳過 self-blur。")
        return
    # 這一步會改寫並重新疊合目錄裡的切片，輸入必須跟 Stage 3 用同一套規則挑選。
    slices = stack_inputs(slices, filt, rules or for_target(target))
    if not slices:
        print(f"    ⏭️ 沒有該疊進 {filt} 的切片，跳過 self-blur。")
        return

    # 依 detector 分組 (NIRCam 每組 4 amp; 非 NIRCam 無 _ampN → 各自成組)
    groups = defaultdict(dict)
    for p in slices:
        name = Path(p).name
        m = re.match(r"(.+)_amp([0-9])_tweakreg\.fits", name)
        if m:
            groups[m.group(1)][int(m.group(2))] = p
        else:
            groups[name][0] = p

    sigma = MIRI_SIGMA if miri else SELFBLUR_SIGMA
    print(f"    🧹 Stage 3.5 self-blur 去條紋 (σ={sigma})：{len(groups)} 個 detector 群組...")
    n_processed = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for amp_paths in groups.values():
            if miri and set(amp_paths) != {0}:
                raise ValueError("MIRI requires one unsplit detector per exposure")
            changed = (
                _process_miri(amp_paths[0])
                if miri
                else _process_detector(amp_paths, sigma, SELFBLUR_MIN_ROW_PIX)
            )
            if changed:
                n_processed += 1

        if n_processed == 0:
            coadd_complete = False
            if Path(coadd_path).exists():
                with fits.open(coadd_path) as h:
                    ext = "SCI" if "SCI" in h else 0
                    coadd_complete = bool(h[ext].header.get("SBLUR", False))
                    if miri:
                        coadd_complete &= h[ext].header.get("SBAXIS") == "COLUMN"
            if coadd_complete:
                print("    ⏭️ 全部切片與 coadd 都已有 SBLUR 完成標記，不重複校正。")
                return False
            print("    🔁 切片已校正但 coadd 尚未完成；從安全檢查點重新疊合。")

        # 重疊 (覆寫既有成品)
        print("    🔁 self-blur 後重新疊合...")
        _custom_median_coadd(slices, coadd_path, s3_dir, {})
        with fits.open(coadd_path, mode="update") as h:
            ext = "SCI" if "SCI" in h else 0
            h[ext].header["SBLUR"] = (True, "self-blur correction complete")
            if miri:
                h[ext].header["SBAXIS"] = "COLUMN"
            h[ext].header["SBSIGMA"] = (float(sigma), "self-blur Gaussian sigma (pixel)")
            h.flush()
    print(f"    ✅ self-blur 完成，成品已更新: {Path(coadd_path).name}")
    return True
