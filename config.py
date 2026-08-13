from pathlib import Path
import os

# ==========================================
# 📂 路徑與目錄設定
# ==========================================
# 請將這裡改成你實際的工作目錄
ROOT_DIR = Path("/mnt/c/Users/happp/Documents/JWST")

# ==========================================
# 🚀 系統與效能設定
# ==========================================
# 控制 OpenMP 和 OpenBLAS 的執行緒數量，避免吃光 CPU
MAX_THREADS = "8"
os.environ["OMP_NUM_THREADS"] = MAX_THREADS
os.environ["OPENBLAS_NUM_THREADS"] = MAX_THREADS

# 為了防止 Stage 3 疊合時 OOM (Out Of Memory)
# Stage 3 疊合時，若「投影後資料 + 權重」兩份暫存立方體預估會超過這個上限，
# 就會改用磁碟 memmap 暫存陣列而不是整個攤開在記憶體裡；未來可以根據你的
# RAM / VRAM 大小調整這個上限。
CHUNK_SIZE_LIMIT_MB = 4096

# Stage 1&2 跨檔案平行處理的 worker 數量 (每個 worker 各自完整處理一個曝光檔案，
# 檔案與檔案之間互不依賴，天然適合平行化)。目前機器只有 11GB RAM，先保守抓 3，
# 之後如果觀察還有記憶體/CPU 餘裕可以再調高。
PIPELINE_MAX_WORKERS = 3

# ==========================================
# 🔭 MAST API 查詢與下載設定
# ==========================================
# MAST 查詢的預設搜尋半徑 (角分)
DEFAULT_SEARCH_RADIUS_ARCMIN = 3
# 網路下載重試次數 (防瞬斷)
DOWNLOAD_RETRIES = 3
DOWNLOAD_TIMEOUT = 60

# ==========================================
# ⚙️ Pipeline 演算法參數
# ==========================================
# TweakReg 寬容模式參數 (給暗天體/MIRI 使用)
TWEAKREG_ABS_REFCAT = 'GAIADR3'
TWEAKREG_SNR_THRESHOLD = 5.0
TWEAKREG_MINOBJ = 5
TWEAKREG_SEARCHRAD = 5.0

# 壞點修復參數
GAUSSIAN_KERNEL_STDDEV = 5

# 跨波段對齊 (astroalign) 找星參數
ALIGNMENT_DETECT_SIGMA = 5.0          # 標準門檻 (背景之上幾個標準差)
ALIGNMENT_DETECT_SIGMA_RELAXED = 2.5  # 找不到星點時的寬容重試門檻
ALIGNMENT_FWHM_PIX = 3.0              # DAOStarFinder 星點 FWHM 估計值 (合成 WCS 畫布像素)
ALIGNMENT_MIN_SOURCES = 4             # 觸發 find_transform 所需最少星點數
ALIGNMENT_MAX_CONTROL_POINTS = 200    # 找星數量上限