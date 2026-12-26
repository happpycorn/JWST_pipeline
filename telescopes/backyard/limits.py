"""盤點門檻與單位慣例。"""

FOCAL_MATCH_FRAC = 0.10       # 無因次，任務規定焦距容許差為登記值的 10%。
TARGET_MATCH_DEG = 1.5        # 度，任務規定的目標比對基本半徑。
SESSION_GAP_H = 3             # 小時，任務規定相鄰影像超過此間隔便分段。
TEMP_MATCH_C = 2              # 攝氏度，設計稿 §3.6 的冷卻相機實測溫差門檻。
EXPOSURE_TOL_FRAC = 0.03      # 無因次，設計稿 §3.6 的曝光容許誤差，相對於最短曝光。
CALIBRATION_NIGHT_DAYS = 7    # 當地曆日，校正檔歸給同批同相機光場的最遠拍攝晚。
SAMPLE_FRAMES = 5             # 張，設計稿 §3.6 的每組實測上限。
PEDESTAL_TOL_ADU = 15         # 原始整數 ADU，任務規定的底值差門檻。
LIGHT_VS_DARK_ADU = 30        # 原始整數 ADU，任務規定的疑似誤標暗場亮度差門檻。
FLAT_CENTER_FRAC = 0.20       # 無因次，任務規定的平場中央取樣寬、高比例。
FLAT_WARN_LOW_FRAC = 0.25     # 無因次，設計稿 §3.6 的去底值後平場亮度下限。
FLAT_WARN_HIGH_FRAC = 0.75    # 無因次，設計稿 §3.6 的去底值後平場亮度警告上限。
FLAT_STOP_HIGH_FRAC = 0.85    # 無因次，設計稿 §3.6 的去底值後平場亮度停止上限。
BIN_INFER_FRAC = 0.01         # 無因次，推算時容許 1% 邊緣裁切。261130 的 3×3 幀比整除尺寸略小。
MIN_CAPTURE_YEAR = 2025       # 當地曆年，任務規定更早的時間視為相機時鐘錯誤。
NIGHT_BOUNDARY_H = 12         # 當地小時，任務規定以中午換晚。
TAIWAN_UTC_OFFSET_H = 8       # 小時，台灣標準時間。
SELECT_BASE = 1              # 幀編號，設計稿 §3.9 記錄 Siril 1.4.1 的 select 從 1 起算。


def exposure_matches(a, b):
    if a is None or b is None:
        return False
    shortest, longest = sorted((a, b))
    return shortest >= 0 and longest <= shortest * (1 + EXPOSURE_TOL_FRAC)


def exposure_ranges_match(a, b):
    if not a or not b:
        return False
    return exposure_matches(min(a[0], b[0]), max(a[-1], b[-1]))

DARK_MAX_ABOVE_BLACK = 50    # 原始 ADU，單眼暗場相對黑位的全圖中位數上限。
DARK_BRIGHT_ABOVE_BLACK = 256  # 原始 ADU，區分暗場裡的孤立熱像素與成片亮點。
DARK_BRIGHT_MAX_FRAC = 0.001 # 無因次，暗場亮像素比例上限。
BIAS_MAX_EXPOSURE_S = 0.01   # 秒，低於此值且符合暗場條件則為偏壓場。
RAW_FLAT_LOW_FRAC = 0.15     # 無因次，原始平場中央去黑位後的亮度下限。
RAW_FLAT_HIGH_FRAC = 0.90    # 無因次，原始平場中央去黑位後的亮度上限。
RAW_FLAT_VARIATION_FRAC = 0.10  # 無因次，中央九宮格去黑位後的中位數全幅差上限。
SIRIL_CONVERT_TIMEOUT_S = 120  # 秒，每組抽樣轉檔。
SIRIL_SOLVE_TIMEOUT_S = 40     # 秒，每次解星。
SOLVE_SCALE_TOL_FRAC = 0.05   # 無因次，相對於器材登記推算值。
FLAT_NO_DARK_MAX_EXPOSURE_S = 1  # 秒，低於此值才建議省略平場底值扣除。
DISK_MARGIN = 1.20  # 無因次，drizzle 峰值公式的安全倍數。M31s ZS73_6D（163 張 6D）實測 73.4e9 B，公式 67.5e9 B（1.09 倍）。
