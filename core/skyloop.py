"""
Stage 3.5：拿疊合成品當天體模型，反推乾淨的逐列 1/f offset。

── 為什麼需要這一步 ─────────────────────────────────────────────

`core/pipeline12.py` 的逐列 destriping 有個先天缺陷：它從單張影像自己的
每一列取統計量當 1/f offset，可是那個統計量分不出「這一列比較亮」是因為
1/f 偏移，還是因為天體剛好在這裡比較亮。`SigmaClip` 遮的是離群值，遮不到
平滑的延展天體，所以星系/星雲會被一列一列扣掉。

實測 offset 與該列亮度的相關係數：
    NGC 5134 F150W (星系)      0.744
    L483 F187N (窄帶星雲)      0.893
    L483 F115W (寬帶暗雲)      0.648
每張切片被扣掉的量不同，拼起來就是成品背景上的矩形階梯 (天空起伏從 26.3%
惡化到 47.4%)。沿 y 高通只能把相關降到 0.30~0.59，代價是條紋除得比較差，
兩邊都不夠好。

── 這一步怎麼做 ─────────────────────────────────────────────────

關鍵在於「天體不隨曝光改變、1/f 隨曝光獨立」：

  1. 用現有流程疊出一張 mosaic。天體是多個 dither 平均出來的，1/f 各曝光
     獨立、平均後被壓掉，所以 mosaic 裡幾乎只剩真實天體。
  2. 把 mosaic 依每張切片自己的 WCS 反投影回該切片的座標系，得到「這張切片
     應該看到的天體」。
  3. residual = 切片 − 天體模型，天體被扣乾淨，只剩雜訊與 1/f。
  4. 對 residual 取逐列中位數 —— 這個 offset 不含任何天體成分。
  5. 扣掉、重新疊合。可以再迭代。

因為第 3 步已經把天體移除，第 4 步的逐列統計不再有「分不出來」的問題，
不需要高通、也不需要猜估計量。
"""
import warnings

import numpy as np
from astropy.io import fits
from astropy.stats import SigmaClip, mad_std
from reproject import reproject_interp

try:
    from config import SKYLOOP_MIN_ROW_PIX
except ImportError:
    SKYLOOP_MIN_ROW_PIX = 20


def _row_offsets_from_residual(residual, mask, min_pix=None):
    """
    對「已扣掉天體模型」的殘差取逐列中位數。

    這裡刻意用單純的中位數，不做高通、也不挑估計量 —— 殘差裡已經沒有天體了，
    那些補償手段的前提 (分不出天體與 1/f) 不再成立。
    """
    if min_pix is None:
        min_pix = SKYLOOP_MIN_ROW_PIX
    ny = residual.shape[0]
    off = np.full(ny, np.nan)
    for r in range(ny):
        v = residual[r][~mask[r]]
        v = v[np.isfinite(v)]
        if v.size >= min_pix:
            off[r] = np.median(v)
    valid = np.isfinite(off)
    if valid.sum() <= 10:
        return None
    # 少數列 (被天體或壞點佔滿) 拿不到自己的 offset，用鄰列內插補回來，
    # 比整列不修正好 —— 1/f 沿 y 是連續變化的。
    idx = np.arange(ny)
    return np.interp(idx, idx[valid], off[valid])


def refine_one_slice(data, slice_wcs, mosaic, mosaic_wcs, sigma=3.0):
    """
    把 mosaic 反投影回這張切片的座標系、扣掉，再從殘差量出乾淨的逐列 offset。

    回傳 (修正後影像, 診斷字典)。反投影不到的地方 (mosaic 邊界外) 會被排除，
    不參與逐列統計。
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model, _ = reproject_interp((mosaic, mosaic_wcs), slice_wcs,
                                    shape_out=data.shape)

    star_mask = SigmaClip(sigma=sigma)(data).mask
    # 天體模型缺值的地方也要排除，否則殘差會是「資料 − NaN」
    bad = star_mask | ~np.isfinite(model) | ~np.isfinite(data)

    residual = data - model
    off = _row_offsets_from_residual(residual, bad)
    if off is None:
        return data, dict(applied=False, reason="rows too few")

    out = data - off[:, None]

    # 診斷：offset 與該列亮度的相關。這一步的重點就是要讓它接近 0 ——
    # 不為 0 就代表殘差裡還有天體沒被扣乾淨。
    lvl = np.full(data.shape[0], np.nan)
    for r in range(data.shape[0]):
        v = data[r][~bad[r]]
        v = v[np.isfinite(v)]
        if v.size >= SKYLOOP_MIN_ROW_PIX:
            lvl[r] = np.median(v)
    ok = np.isfinite(lvl)
    corr = float(np.corrcoef(lvl[ok], off[ok])[0, 1]) if ok.sum() > 10 else np.nan

    return out, dict(applied=True, corr=corr,
                     amp=float(mad_std(np.diff(off))),
                     rng=float(np.nanmax(off) - np.nanmin(off)),
                     model_cover=float(np.isfinite(model).mean()))
