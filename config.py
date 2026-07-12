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
# 未來可以根據你的 RAM / VRAM 大小調整分塊處理的上限
CHUNK_SIZE_LIMIT_MB = 4096 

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