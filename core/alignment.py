import gc
import json
import os
import sys
import warnings
from datetime import datetime, timezone
import numpy as np
from pathlib import Path
from scipy.ndimage import binary_fill_holes

from astropy.io import fits
from astropy.convolution import Gaussian2DKernel, interpolate_replace_nans
from astropy.stats import sigma_clipped_stats

from reproject import reproject_interp
from reproject.mosaicking import find_optimal_celestial_wcs

import astroalign as aa
from photutils.detection import DAOStarFinder

# 🔍 神奇導航補丁
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

try:
    from config import (
        ROOT_DIR, GAUSSIAN_KERNEL_STDDEV,
        ALIGNMENT_DETECT_SIGMA, ALIGNMENT_DETECT_SIGMA_RELAXED,
        ALIGNMENT_FWHM_PIX, ALIGNMENT_MIN_SOURCES,
        ALIGNMENT_MAX_CONTROL_POINTS,
        ALIGNMENT_REFINE_ENABLED, ALIGNMENT_MAX_DISPLACEMENT_PIX,
        ALIGNMENT_MAX_ROTATION_DEG, ALIGNMENT_MAX_SCALE_FRAC,
        ALIGNMENT_MAX_MATCH_RMS_PIX, ALIGNMENT_PRESERVE_NAN,
    )
except ImportError:
    ROOT_DIR = Path("./")
    GAUSSIAN_KERNEL_STDDEV = 5
    ALIGNMENT_DETECT_SIGMA = 5.0
    ALIGNMENT_DETECT_SIGMA_RELAXED = 2.5
    ALIGNMENT_FWHM_PIX = 3.0
    ALIGNMENT_MIN_SOURCES = 4
    ALIGNMENT_MAX_CONTROL_POINTS = 200
    ALIGNMENT_REFINE_ENABLED = False
    ALIGNMENT_MAX_DISPLACEMENT_PIX = 3.0
    ALIGNMENT_MAX_ROTATION_DEG = 0.10
    ALIGNMENT_MAX_SCALE_FRAC = 0.002
    ALIGNMENT_MAX_MATCH_RMS_PIX = 1.0
    ALIGNMENT_PRESERVE_NAN = True

def _fix_nans_and_edges(aligned_data, footprint, stddev=GAUSSIAN_KERNEL_STDDEV,
                        preserve_nan=ALIGNMENT_PRESERVE_NAN):
    """修補足跡內部的 NaN；足跡外預設保留 NaN，不再混同真實零通量。"""
    footprint_mask = footprint > 0.5
    solid_footprint = binary_fill_holes(footprint_mask)
    internal_nans = solid_footprint & np.isnan(aligned_data)
    nan_count = np.sum(internal_nans)
    
    if nan_count > 0:
        print(f"    💉 偵測到 {nan_count} 個內部壞點，啟動高斯修復...")
        temp_data = aligned_data.copy()
        temp_data[~footprint_mask] = 0.0 
        temp_data[internal_nans] = np.nan 

        kernel = Gaussian2DKernel(x_stddev=stddev)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fixed_data = interpolate_replace_nans(temp_data, kernel)
        
        aligned_data[internal_nans] = fixed_data[internal_nans]

    aligned_data[~solid_footprint] = np.nan if preserve_nan else 0.0 # type: ignore
    if not preserve_nan:
        aligned_data = np.nan_to_num(aligned_data, nan=0.0)
    return aligned_data

def _detect_sources(data, sigma=ALIGNMENT_DETECT_SIGMA, fwhm=ALIGNMENT_FWHM_PIX,
                     max_sources=ALIGNMENT_MAX_CONTROL_POINTS):
    """
    用 DAOStarFinder 在給定的統計門檻下偵星，回傳依亮度排序的 (x, y) 座標陣列。
    偵測失敗或找不到星點時回傳空陣列，不丟例外。
    """
    try:
        mean, median, std = sigma_clipped_stats(data, sigma=3.0, maxiters=5)
        finder = DAOStarFinder(fwhm=fwhm, threshold=sigma * std)
        sources = finder(data - median)
    except Exception as e:
        print(f"    ⚠️ 偵星時發生錯誤: {e}")
        return np.empty((0, 2))

    if sources is None or len(sources) == 0:
        return np.empty((0, 2))

    sources.sort('flux', reverse=True)
    if len(sources) > max_sources:
        sources = sources[:max_sources]

    return np.column_stack((sources['xcentroid'], sources['ycentroid']))


def _transform_diagnostics(transf, matches, shape):
    """量出 similarity transform 的真實幾何影響，不能只看 translation 欄位。"""
    ny, nx = shape
    probes = np.array([
        [0.0, 0.0], [nx - 1.0, 0.0], [0.0, ny - 1.0],
        [nx - 1.0, ny - 1.0], [(nx - 1.0) / 2, (ny - 1.0) / 2],
    ])
    displacement = np.linalg.norm(np.asarray(transf(probes)) - probes, axis=1)

    match_rms = float("nan")
    n_matches = 0
    if matches is not None and len(matches) == 2:
        source, target = (np.asarray(x, dtype=float) for x in matches)
        n_matches = len(source)
        if n_matches:
            residual = np.linalg.norm(np.asarray(transf(source)) - target, axis=1)
            match_rms = float(np.sqrt(np.mean(residual ** 2)))

    return {
        "scale": float(transf.scale),
        "rotation_deg": float(np.degrees(transf.rotation)),
        "translation_x": float(transf.translation[0]),
        "translation_y": float(transf.translation[1]),
        "max_displacement_pix": float(np.max(displacement)),
        "center_displacement_pix": float(displacement[-1]),
        "match_rms_pix": match_rms,
        "n_matches": n_matches,
    }


def _validate_transform(transf, matches, shape):
    """回傳 ``(accepted, diagnostics, reasons)``。"""
    diag = _transform_diagnostics(transf, matches, shape)
    reasons = []
    if diag["max_displacement_pix"] > ALIGNMENT_MAX_DISPLACEMENT_PIX:
        reasons.append(
            f"畫布實際最大位移 {diag['max_displacement_pix']:.3f}px > "
            f"{ALIGNMENT_MAX_DISPLACEMENT_PIX:.3f}px"
        )
    if abs(diag["rotation_deg"]) > ALIGNMENT_MAX_ROTATION_DEG:
        reasons.append(
            f"旋轉 {diag['rotation_deg']:.5f}° > {ALIGNMENT_MAX_ROTATION_DEG:.5f}°"
        )
    if abs(diag["scale"] - 1.0) > ALIGNMENT_MAX_SCALE_FRAC:
        reasons.append(
            f"尺度差 {abs(diag['scale'] - 1.0):.6f} > {ALIGNMENT_MAX_SCALE_FRAC:.6f}"
        )
    if not np.isfinite(diag["match_rms_pix"]):
        reasons.append("沒有可驗證的匹配殘差")
    elif diag["match_rms_pix"] > ALIGNMENT_MAX_MATCH_RMS_PIX:
        reasons.append(
            f"匹配 RMS {diag['match_rms_pix']:.3f}px > {ALIGNMENT_MAX_MATCH_RMS_PIX:.3f}px"
        )
    return not reasons, diag, reasons


def _calculate_and_apply_shift(ref_data, moving_data):
    """
    💎 核心：兩層 fallback 的跨波段精對齊 (photutils 明確偵星 + astroalign 特徵匹配)
    標準門檻 → 寬容門檻 依序嘗試，找不到足夠可信的星點匹配就放棄精對齊並大聲警告，
    不套用未經驗證的猜測位移。

    （原本這裡還有第三層全圖相位相關 (PCC) 保底方案，但 PCC 是拿整張圖的像素分佈
    做結構比對，前提是兩張圖在同一位置長得像 —— 這對跨濾鏡瀰漫星雲資料不成立
    （不同濾鏡看到的物理結構本來就不同），且 PCC 沒有可信度指標可用來分辨「找到
    真實偏移」還是「雜訊裡矇到的偽峰值」，實測下來不可靠，已移除。）
    """
    print("    🌟 啟動星點幾何特徵比對 (Astroalign)...")

    # Astroalign 在偵星/比對時對 NaN 很敏感，這裡用中位數填補避免產生銳利的人工邊緣
    ref_median = np.nanmedian(ref_data)
    mov_median = np.nanmedian(moving_data)
    ref_calc = np.nan_to_num(ref_data, nan=ref_median)
    mov_calc = np.nan_to_num(moving_data, nan=mov_median)

    # --- 第一、二層：standard → relaxed 兩種門檻各嘗試一次 ---
    for tier_name, sigma in [("標準", ALIGNMENT_DETECT_SIGMA),
                              ("寬容", ALIGNMENT_DETECT_SIGMA_RELAXED)]:
        ref_sources = _detect_sources(ref_calc, sigma=sigma)
        mov_sources = _detect_sources(mov_calc, sigma=sigma)
        print(f"    🔭 [{tier_name}門檻 σ={sigma}] 偵測到 {len(ref_sources)} 個參考星點 / "
              f"{len(mov_sources)} 個目標星點")

        if len(ref_sources) < ALIGNMENT_MIN_SOURCES or len(mov_sources) < ALIGNMENT_MIN_SOURCES:
            continue

        try:
            transf, matches = aa.find_transform(mov_sources, ref_sources)
            accepted, diag, reasons = _validate_transform(
                transf, matches, moving_data.shape
            )
            print(
                "    📏 候選變換："
                f"中心位移={diag['center_displacement_pix']:.3f}px，"
                f"最大位移={diag['max_displacement_pix']:.3f}px，"
                f"旋轉={diag['rotation_deg']:.5f}°，尺度={diag['scale']:.7f}，"
                f"匹配 RMS={diag['match_rms_pix']:.3f}px (n={diag['n_matches']})"
            )
            if not accepted:
                print(f"    ⚠️ [{tier_name}門檻] 拒絕不合理的候選變換：{'；'.join(reasons)}")
                continue

            print("    推移影像中...")
            aligned_moving_data, _ = aa.apply_transform(
                transf, moving_data, ref_data, fill_value=np.nan
            )
            new_footprint = (~np.isnan(aligned_moving_data)).astype(float)
            return aligned_moving_data, new_footprint

        except aa.MaxIterError:
            print(f"    ⚠️ [{tier_name}門檻] 星點數量足夠但無法收斂匹配，嘗試下一層...")
            continue
        except Exception as e:
            print(f"    ⚠️ [{tier_name}門檻] Astroalign 發生未預期錯誤: {e}，嘗試下一層...")
            continue

    # 兩層門檻都找不到足夠可信的星點匹配 —— 不亂猜，直接沿用原始 WCS 投影結果並大聲警告
    print("    ❌ WARNING：標準與寬容門檻皆找不到可信的星點匹配，此波段將不會被精對齊，"
          "直接沿用原始 WCS 投影結果！")
    new_footprint = (~np.isnan(moving_data)).astype(float)
    return moving_data, new_footprint


def _resolve_inputs(target_path: Path, filters=None):
    if filters is None:
        files = sorted(target_path.glob("*/04_stage3/*final_i2d.fits"))
        return files

    files = []
    seen = set()
    for filt in filters:
        if filt in seen:
            continue
        seen.add(filt)
        products = sorted((target_path / filt / "04_stage3").glob("*final_i2d.fits"))
        if len(products) != 1:
            raise RuntimeError(
                f"{filt}: 預期恰好一個 Stage 3 成品，實際找到 {len(products)} 個"
            )
        files.append(products[0])
    return files


def _write_manifest(path: Path, payload: dict):
    """原子更新狀態檔；行程中斷時不會留下半份 JSON。"""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def run_alignment(target: str, filters=None, refine=None, allow_stale=False,
                  reference_filter=None, output_dir=None):
    """
    把明確指定的 Stage 3 成品投影到共同畫布。

    ``filters=None`` 才會掃描目標下所有成品；正式 driver 應傳入任務清單，避免
    悄悄對不完整或混有舊檔的資料集工作。既有輸出若含本次範圍外的波段，預設
    拒絕覆寫，必須由呼叫端明確 ``allow_stale=True``。
    指定 ``output_dir`` 時須使用尚未建立的目錄，可獨立保存一組投影。
    """
    target_path = Path(ROOT_DIR) / target
    fits_files = _resolve_inputs(target_path, filters)
    if not fits_files:
        raise RuntimeError(f"{target}: 找不到可對齊的 Stage 3 成品")

    refine = ALIGNMENT_REFINE_ENABLED if refine is None else bool(refine)
    if reference_filter and not refine:
        raise ValueError("reference_filter 只有在 refine=True 時才有意義")
    if reference_filter:
        matches = [p for p in fits_files if p.parent.parent.name == reference_filter]
        if not matches:
            raise RuntimeError(f"指定的參考波段 {reference_filter} 不在本次輸入中")
        fits_files = matches + [p for p in fits_files if p != matches[0]]

    if output_dir is None:
        output_dir = target_path / "05_Aligned"
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_dir = Path(output_dir).absolute()
        output_dir.mkdir(parents=True, exist_ok=False)

    selected = [p.parent.parent.name for p in fits_files]
    existing = {p.stem.removeprefix("aligned_") for p in output_dir.glob("aligned_*.fits")}
    stale = sorted(existing - set(selected))
    if stale and not allow_stale:
        raise RuntimeError(
            f"{output_dir} 含有本次輸入範圍外的舊產品："
            f"{', '.join(stale)}。請先封存它們，或明確使用 allow_stale。"
        )

    manifest_path = output_dir / "alignment_manifest.json"
    manifest = {
        "schema_version": 2,
        "status": "running",
        "target": target,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "filters": selected,
        "refine_enabled": refine,
        "reference_filter": selected[0] if refine else None,
        "preserve_nan": bool(ALIGNMENT_PRESERVE_NAN),
        "footprint": "finite input after reprojection, before edge and hole repair",
        "stale_outputs_allowed": stale,
        "inputs": [
            {
                "path": str(p),
                "size": p.stat().st_size,
                "mtime_ns": p.stat().st_mtime_ns,
            }
            for p in fits_files
        ],
    }
    _write_manifest(manifest_path, manifest)

    print(f"🎯 找到 {len(fits_files)} 個波段，計算全局畫布...")
    print(f"🧭 第二階 astroalign 精修：{'啟用' if refine else '停用（純 WCS 投影）'}")

    hduls = [fits.open(f) for f in fits_files]
    sci_hdus = [h['SCI'] if 'SCI' in h else (h[1] if len(h)>1 else h[0]) for h in hduls]
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        synth_wcs, synth_shape = find_optimal_celestial_wcs(sci_hdus)

    # 這個畫布是所有波段的聯集，解析度取最細的那個 (NIRCam SW 0.031"/px)，
    # 所以會比任何單一波段都大 —— 印出來才知道後面每張 reproject 要吃多少記憶體。
    print(f"📏 全局畫布尺寸: {synth_shape[1]} x {synth_shape[0]} 像素 "
          f"({synth_shape[0] * synth_shape[1] / 1e6:.0f} Mpix，float64 單張約 "
          f"{synth_shape[0] * synth_shape[1] * 8 / 2**30:.1f} GiB)")

    for hdul in hduls: hdul.close()

    reference_data = None # 第一張圖將作為基準

    for f in fits_files:
        filter_name = f.parent.parent.name
        print(f"\n🔄 處理波段 [{filter_name}]...")
        out_filename = output_dir / f"aligned_{filter_name}.fits"

        with fits.open(f) as hdul:
            ext = 'SCI' if 'SCI' in hdul else 0
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                print("  -> 第一階：WCS 物理投影...")
                aligned_data, footprint = reproject_interp(
                    hdul[ext], synth_wcs, shape_out=synth_shape, return_footprint=True
                )

        # ---------------------------------------------------------
        # ⭐️ 第二階：星點特徵精對齊
        if refine and reference_data is None:
            print("  📌 將此波段設為基準參考星圖 (Reference Image)")
            reference_data = aligned_data.copy()
        elif refine:
            aligned_data, footprint = _calculate_and_apply_shift(reference_data, aligned_data)
        # ---------------------------------------------------------

        print("  -> 邊緣清理與壞點修復...")
        observed_mask = (footprint > 0.5) & np.isfinite(aligned_data)
        clean_data = _fix_nans_and_edges(aligned_data, footprint)

        new_header = synth_wcs.to_header()
        new_header["ALNREFIN"] = (refine, "astroalign refinement enabled")
        new_header["ALNNAN"] = (bool(ALIGNMENT_PRESERVE_NAN), "outside footprint stored as NaN")
        with fits.open(f) as hdul:
            source_headers = [hdul[0].header]
            if 'SCI' in hdul:
                source_headers.append(hdul['SCI'].header)
            for key in ['TELESCOP', 'INSTRUME', 'FILTER', 'PUPIL', 'DETECTOR',
                        'EFFEXPTM', 'BUNIT']:
                for source_header in source_headers:
                    if key in source_header:
                        new_header[key] = source_header[key]
                        break

        primary = fits.PrimaryHDU(clean_data, new_header)
        footprint_hdu = fits.CompImageHDU(
            observed_mask.astype(np.uint8), name="FOOTPRINT", compression_type="RICE_1"
        )
        footprint_hdu.header["MASKTYPE"] = ("OBSERVED", "Finite pixels before hole repair")
        tmp_output = out_filename.with_suffix(out_filename.suffix + ".tmp")
        fits.HDUList([primary, footprint_hdu]).writeto(tmp_output, overwrite=True)
        os.replace(tmp_output, out_filename)
        print(f"  💾 儲存成功: {out_filename.name}")

        del aligned_data, footprint, clean_data, observed_mask, primary, footprint_hdu
        gc.collect()

    manifest["status"] = "complete"
    manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["outputs"] = [str(output_dir / f"aligned_{filt}.fits") for filt in selected]
    _write_manifest(manifest_path, manifest)
    print(f"\n🎉 {target} 全波段輪廓對齊完畢！")
    return True
