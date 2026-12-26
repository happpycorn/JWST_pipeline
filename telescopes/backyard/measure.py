"""抽讀 FITS 計算原始 ADU 的影像統計。"""

from math import floor
from statistics import median

import numpy as np

from . import fitsio, limits


def sample_frames(frames):
    count = min(len(frames), limits.SAMPLE_FRAMES)
    if count <= 1:
        return frames[:count]
    indices = [round(index * (len(frames) - 1) / (count - 1)) for index in range(count)]
    return [frames[index] for index in indices]


def inferred_binning(width, height, camera):
    if not width or not height or width <= 0 or height <= 0:
        return None
    x_ratio, y_ratio = camera['width'] / width, camera['height'] / height
    candidate = round((x_ratio + y_ratio) / 2)
    if candidate <= 0:
        return None
    if all(abs(ratio - 1) <= limits.BIN_INFER_FRAC
           for ratio in (x_ratio / candidate, y_ratio / candidate, x_ratio / y_ratio)):
        return candidate
    return None


def pixel_stats(path, white_adu, *, central=False, raw_black_adu=None, raw_cfa=False):
    image, header = fitsio.read_image(path)
    if image.ndim not in (2, 3) or image.size == 0:
        raise ValueError('FITS 影像沒有可量測的二維像素平面。')
    scale = fitsio.adu_scale(header)
    # Siril 1.4.5 的 6D CR2 無去馬賽克轉檔實測為 BITPIX=16、BZERO=32768、
    # BSCALE=1。套用 FITS 的偏移後已是原生 14 位元 ADU，毋須乘或除以 4。
    if raw_cfa and (image.ndim != 2 or not header.get('BAYERPAT')):
        raise ValueError('Siril 轉檔結果須為保留 BAYERPAT 的單平面 CFA FITS。')
    if scale != 1:
        image *= scale
    np.rint(image, out=image)
    if not np.isfinite(image).all():
        raise ValueError('FITS 像素含無效數值，請確認檔案是否完整。')
    height, width = image.shape[-2:]
    result = dict(width=width, height=height, median_adu=float(np.median(image)),
                  saturated_px=int(np.count_nonzero(image >= white_adu)) if white_adu is not None else None,
                  total_px=int(image.size), fits_float_to_adu=scale)
    if result['saturated_px'] is not None:
        result['saturated_fraction'] = result['saturated_px'] / result['total_px']
    if raw_cfa:
        result.update(min_adu=float(image.min()), max_adu=float(image.max()), bitpix=header['BITPIX'],
                      bzero=header.get('BZERO', 0), bscale=header.get('BSCALE', 1), bayerpat=header['BAYERPAT'])
    if raw_black_adu is not None:
        bright = image >= raw_black_adu + limits.DARK_BRIGHT_ABOVE_BLACK
        result['bright_fraction'] = np.count_nonzero(bright) / image.size
    if scale != 1:
        result['median_normalized'] = result['median_adu'] / scale
    if central:
        crop_y = max(1, floor(height * limits.FLAT_CENTER_FRAC))
        crop_x = max(1, floor(width * limits.FLAT_CENTER_FRAC))
        top, left = (height - crop_y) // 2, (width - crop_x) // 2
        region = image[..., top:top + crop_y, left:left + crop_x]
        result['center_median_adu'] = float(np.median(region))
        if scale != 1:
            result['center_median_normalized'] = result['center_median_adu'] / scale
        if raw_black_adu is not None and min(crop_x, crop_y) >= 3:
            tiles_from = region
            if raw_cfa and min(crop_x, crop_y) >= 6:
                # CFA 馬賽克上 R、G、B 的亮度差很多（彩色平場尤其明顯），直接取方塊中位數會在顏色之間跳。
                # 先把每個 2×2（一組 RGGB）加總成超像素，再比九宮格；加總後要除以 4 才是每像素 ADU。
                h2, w2 = (region.shape[-2] // 2) * 2, (region.shape[-1] // 2) * 2
                cut = region[..., :h2, :w2]
                tiles_from = (cut[..., 0::2, 0::2] + cut[..., 0::2, 1::2] + cut[..., 1::2, 0::2] + cut[..., 1::2, 1::2]) / 4
            levels = [float(np.median(tile)) for row in np.array_split(tiles_from, 3, axis=-2)
                      for tile in np.array_split(row, 3, axis=-1)]
            signal = result['center_median_adu'] - raw_black_adu
            result['center_variation_fraction'] = (max(levels) - min(levels)) / signal if signal > 0 else None
    return result


def summarize(samples):
    result = {'samples': samples}
    for key in ('median_adu', 'median_normalized', 'center_median_adu', 'center_median_normalized',
                'bright_fraction', 'center_variation_fraction'):
        values = [sample[key] for sample in samples if sample.get(key) is not None]
        result[key] = median(values) if values else None
    counts = [sample['saturated_px'] for sample in samples if sample['saturated_px'] is not None]
    result['saturated_px'] = sum(counts) if counts else None
    result['saturated_fraction'] = (sum(counts) / sum(sample['total_px'] for sample in samples
                                                     if sample['saturated_px'] is not None)) if counts else None
    return result


def raw_kind(sample, black, white, exposure_s):
    if black is None or white is None or white <= black:
        return None
    if (sample['median_adu'] - black < limits.DARK_MAX_ABOVE_BLACK and
            sample['bright_fraction'] <= limits.DARK_BRIGHT_MAX_FRAC):
        if exposure_s is None:
            return None
        return 'bias' if exposure_s < limits.BIAS_MAX_EXPOSURE_S else 'dark'
    center_fraction = (sample['center_median_adu'] - black) / (white - black)
    variation = sample.get('center_variation_fraction')
    if (limits.RAW_FLAT_LOW_FRAC <= center_fraction <= limits.RAW_FLAT_HIGH_FRAC and
            variation is not None and variation < limits.RAW_FLAT_VARIATION_FRAC):
        return 'flat'
    return 'light'
