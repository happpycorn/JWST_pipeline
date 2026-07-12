import gc
import warnings
import numpy as np
from pathlib import Path
from scipy.ndimage import binary_fill_holes

from astropy.io import fits
from astropy.convolution import Gaussian2DKernel, interpolate_replace_nans

from reproject import reproject_interp
from reproject.mosaicking import find_optimal_celestial_wcs

ROOT_DIR = Path("/mnt/c/Users/happp/Documents/JWST")

def _fixNansAndEdges(aligned_data, footprint, stddev=5):
    footprint_mask = footprint > 0.5
    solid_footprint = binary_fill_holes(footprint_mask)
    internal_nans = solid_footprint & np.isnan(aligned_data)
    nan_count = np.sum(internal_nans)
    
    if nan_count > 0:
        print(f"  💉 偵測到 {nan_count} 個內部壞點，啟動高斯修復...")
        temp_data = aligned_data.copy()
        temp_data[~footprint_mask] = 0.0 
        temp_data[internal_nans] = np.nan 

        kernel = Gaussian2DKernel(x_stddev=stddev)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fixed_data = interpolate_replace_nans(temp_data, kernel)
        
        aligned_data[internal_nans] = fixed_data[internal_nans]

    aligned_data[~solid_footprint] = 0.0 # type: ignore
    aligned_data = np.nan_to_num(aligned_data, nan=0.0)
    
    return aligned_data

def _createMaxQualityCanvas(fits_files):
    hduls = [fits.open(f) for f in fits_files]
    sci_hdus = []
    for h in hduls:
        if 'SCI' in h: sci_hdus.append(h['SCI'])
        elif len(h) > 1: sci_hdus.append(h[1])
        else: sci_hdus.append(h[0])
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        synth_wcs, synth_shape = find_optimal_celestial_wcs(sci_hdus)
        
    print(f"畫布尺寸將會是: {synth_shape[1]} x {synth_shape[0]} 像素")
    
    for hdul in hduls: hdul.close()
        
    return synth_wcs, synth_shape

def _getS3Files(target: str) -> list:
    target_path = ROOT_DIR / target # type: ignore
    if not target_path.exists(): return []
        
    i2d_files = list(target_path.rglob("04_stage3/*_i2d.fits"))
    return i2d_files

def run_alignment(target: str):        
    fits_files = _getS3Files(target)
    if not fits_files:
        print(f"❌ 找不到 {target} 的任何 04_stage3 檔案，請確認 Pipeline 有確實跑完。")
        return False

    print(f"✅ 找到 {len(fits_files)} 個待對齊的波段。")

    output_dir = ROOT_DIR / target / "05_Aligned" # type: ignore
    output_dir.mkdir(parents=True, exist_ok=True)

    synth_wcs, synth_shape = _createMaxQualityCanvas(fits_files)

    # 2. 迴圈處理投影
    for f in fits_files:
        filter_name = f.parent.parent.name # 從路徑推斷濾鏡名稱 (例如 F090W)
        print(f"\n🔄 處理波段 [{filter_name}]: {f.name}")
        
        out_filename = output_dir / f"aligned_{filter_name}.fits"
        if out_filename.exists():
            print("  ✅ 已存在，跳過。")
            continue

        with fits.open(f) as hdul:
            ext = 'SCI' if 'SCI' in hdul else 0
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                print("  -> 無損投影中...")
                aligned_data, footprint = reproject_interp(
                    hdul[ext], synth_wcs, shape_out=synth_shape, return_footprint=True
                )

        print("  -> 修復與清洗...")
        clean_data = _fixNansAndEdges(aligned_data, footprint)
        
        new_header = synth_wcs.to_header()
        with fits.open(f) as hdul:
            for key in ['INSTRUME', 'FILTER', 'DETECTOR', 'EFFEXPTM']:
                if key in hdul[0].header: # type: ignore
                    new_header[key] = hdul[0].header[key] # type: ignore

        fits.writeto(out_filename, clean_data, new_header, overwrite=True)
        print(f"  💾 儲存成功: {out_filename.name}")

        del aligned_data, footprint, clean_data
        gc.collect()

    print(f"\n🎉 {target} 全波段對齊完畢！檔案已存於: {output_dir}")
    return True
