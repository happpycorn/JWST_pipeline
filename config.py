from pathlib import Path
import os

# ==========================================
# 📂 路徑與目錄設定
# ==========================================
# 請將這裡改成你實際的工作目錄
ROOT_DIR = Path("/mnt/c/Users/happp/Documents/JWST")

# ==========================================
# 📚 CRDS 參考檔快取設定
# ==========================================
# jwst 管線的每一個校正步驟都要跟 CRDS 拿參考檔。如果沒設這兩個環境變數，
# crds 套件會退回 STScI 內部的預設路徑 /grp/crds/cache，在這台機器上當然
# 不存在，Stage 1 一開始就會丟 "(FATAL) CRDS server connection and cache
# load FAILED. Cannot continue."。ROOT_DIR 底下已經有一份下載好的完整快取
# (references 就有 91GB)，直接指過去，順便省下重新下載的頻寬。
#
# ⚠️ 這段必須在 `import jwst` 之前執行 —— crds 套件在 import 當下就會把這些
# 環境變數讀進模組層級的全域變數，之後再改就來不及了。core/ 底下的模組都是
# 先 import jwst 才 import config，所以進入點 (main.py 等) 必須把 config
# 放在所有 core.* 之前 import。
os.environ.setdefault("CRDS_PATH", str(ROOT_DIR / "CRDS_cache"))
os.environ.setdefault("CRDS_SERVER_URL", "https://jwst-crds.stsci.edu")

# ==========================================
# 🚀 系統與效能設定
# ==========================================
# 控制 OpenMP 和 OpenBLAS 的執行緒數量，避免吃光 CPU
MAX_THREADS = "8"
os.environ["OMP_NUM_THREADS"] = MAX_THREADS
os.environ["OPENBLAS_NUM_THREADS"] = MAX_THREADS

# 為了防止 Stage 3 疊合時 OOM (Out Of Memory)
# Stage 3 疊合是逐「橫帶」處理的，每一帶會把跟它重疊的那幾張圖攤開成
# (張數, 帶高, 畫布寬) 的立方體。這個上限就是那一步的峰值記憶體預算：帶高
# 會自動從預算回推 (見 core/mosaic.py 的 _pick_stack_chunk_size)，所以這個
# 數字調大 = 每帶處理更多列、比較快但吃更多 RAM，調小則相反。抓 4096 是
# 因為這台機器只有 11GB RAM，得留餘裕給 sigma_clip 的暫存。
CHUNK_SIZE_LIMIT_MB = 4096

# 投影暫存 (每張圖各自的小塊 .npy) 要放在「原生 Linux 檔案系統」，不能放在
# ROOT_DIR (它在 WSL 掛載的 Windows 磁碟機上，走 9p 協定)。實測過 numpy 在
# 9p 掛載點上對這種大陣列會直接丟 OSError: [Errno 5] Input/output error，
# 換成這裡 (系統原生的 ext4) 才能正常建立。最終疊合完的圖還是存回 ROOT_DIR。
COADD_TMP_DIR = Path("/tmp/jwst_coadd_tmp")

# Stage 6 (PCA) 的暫存，跟上面同樣的理由放在原生 ext4：三個主成分的輸出各約
# 970 MB，總共 2.9 GB，用 np.memmap 逐塊寫進來、全部填完才轉存成 FITS。
PCA_TMP_DIR = Path("/tmp/jwst_pca_tmp")

# PCA 每次處理幾列。15 個波段 × 242 Mpix × float64 = 29 GB，一次載不進 11GB
# 的記憶體，所以協方差累加與投影都是逐橫帶做。100 列時單帶約 15 × 100 ×
# 14959 × 8 B = 180 MB，加上遮罩與暫存還有很大餘裕。
PCA_CHUNK_ROWS = 100

# ==========================================
# Stage 7：解捲積
# ==========================================
# 理論 PSF 由 STPSF (原 WebbPSF) 產生，但 stpsf 要求 numpy<2.4.0 而這裡是
# 2.4.4，裝在一起會把 numpy 降級、連帶影響管線。所以 stpsf 另外裝在自己的
# 虛擬環境，main.py 以子行程呼叫、靠 FITS 檔當介面。
# stpsf_env 跟 jwst_env 一樣留在專案目錄旁 (那是環境不是資料)，但 129 MB 的
# 參考資料放在 ROOT_DIR 底下，跟 CRDS_cache 同一層 —— 兩者性質相同，都是外部
# 下載的參考檔，集中在資料碟才好備份與搬移。
STPSF_PYTHON = Path(__file__).parent / "stpsf_env" / "bin" / "python"
STPSF_DATA = ROOT_DIR / "stpsf_data" / "stpsf-data"

# Stage 3 疊合完是否自動接著做解捲積。
DECONV_ENABLED = True

# Richardson-Lucy 的迭代次數。沒有「正確答案」：越多越銳利，也越放大雜訊、
# 在亮源周圍產生振鈴。15 是保守起點。
DECONV_ITERATIONS = 15

# PSF 核心的邊長 (像素，會取奇數) 與計算時的視場 (角秒)。
DECONV_PSF_SIZE = 33
DECONV_PSF_FOV = 4.0

# Stage 1&2 跨檔案平行處理的 worker 數量 (每個 worker 各自完整處理一個曝光檔案，
# 檔案與檔案之間互不依賴，天然適合平行化)。目前機器只有 11GB RAM，先保守抓 3，
# 之後如果觀察還有記憶體/CPU 餘裕可以再調高。
PIPELINE_MAX_WORKERS = 3

# Stage 3 疊合時「投影與羽化」那一步專用的平行度，刻意跟 PIPELINE_MAX_WORKERS
# 分開設定。這一步的輸入 (equalize_backgrounds 回傳的全部原始解析度影像，
# 常駐記憶體幾 GB 不放) 加上每個 worker 手上正在算的全畫布暫存陣列 (大範圍
# mosaic 一張就將近 1GB)，疊起來很容易把 11GB RAM 榨乾到逼近 OOM。先降到
# 1 (等於序列執行) 換取穩定，之後如果確定這台機器記憶體有餘裕、或者畫布
# 沒那麼大，再調高換速度。
COADD_REPROJECT_WORKERS = 1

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
#
# 🌟 snr / searchrad / tolerance 這三個值是 2026-08-16 為了修 MIRI 星點分裂而
# 放寬的。原本 snr=5.0 / searchrad=5.0 / tolerance=0.7 之下，F1000W 的 16 張
# 曝光每張只偵測到 50-68 顆星，曝光之間的「相對對齊」有 5 張失敗 (visit
# 012004 那 4 張只匹配到 2 顆、低於 minobj=5，另有 1 張 0 顆)，結果 16 張的
# WCS 修正量全距達 0.29 角秒 ≈ 3.7 像素，疊起來星點就分裂成雙影。
# 放寬之後每張偵測到 71-109 顆，改由 GAIA 絕對對齊 (140 個匹配) 統一處理全部
# 曝光，修正量全距縮到 0.036 角秒 ≈ 0.33 像素。
#
# ⚠️ 這組值只在 MIRI (F1000W) 上驗證過。NIRCam 短波長的星點密度高出很多，
# 沒有實測過這組參數在那邊是不是同樣合適 —— 之後要跑 F140M/F187N/F210M/F212N
# 時記得先確認。
TWEAKREG_ABS_REFCAT = 'GAIADR3'
TWEAKREG_SNR_THRESHOLD = 3.0
TWEAKREG_MINOBJ = 5
TWEAKREG_SEARCHRAD = 15.0
TWEAKREG_TOLERANCE = 1.5

# TweakReg 內部 (stpipe/tweakwcs) 的日誌等級。預設 ERROR 是為了讓管線輸出乾淨，
# 但它會把「這張曝光只匹配到 2 顆星」這種關鍵失敗訊號一起吃掉 —— 上面那個星點
# 分裂問題就是因為看不到這些訊息而多繞了很久。要診斷對齊問題時改成 "INFO"。
STPIPE_LOG_LEVEL = "ERROR"

# 1/f 除噪的 Background2D 參數。
#
# exclude_percentile 是「方格裡最多可以有多少比例的像素被遮罩，還算堪用」。
# photutils 預設 10，意思是只收遮罩不到 10% 的方格 —— 這在稀疏視野沒問題，
# 但 NGC 6528 這種核球球狀星團視野擠滿恆星，sigma-clip 遮罩掉 13% 的像素，
# 64 個方格沒有一個合格，Background2D 直接丟例外、整批檔案全部失敗。
#
# 改成階梯式嘗試：從最嚴格的開始，失敗就放寬。實測放寬並不會改變答案 ——
# 同一張切片在 30/50/70/90 之下算出的背景中位數是 0.410513 / 0.410628 /
# 0.410479 / 0.410479，相對差只有 1e-4。放寬只是讓更多方格有資格參與統計，
# 不是拿準確度換穩健度。
DESTRIPE_EXCLUDE_PERCENTILES = (10.0, 30.0, 50.0, 90.0)

# 壞點修復參數
GAUSSIAN_KERNEL_STDDEV = 5

# 只想保留特定 target 時的排除清單 (子字串比對，忽略大小寫)。下載階段 (拿
# MAST 的 target_name 比對) 跟 Stage 3 (拿本地 FITS 檔頭的 TARGPROP 比對)
# 都會套用這份清單。
# - "OFF-FIELD"：背景校準空場，不是目標本體，一律排除。
# - "159S"：N159 這個複合體裡分開快 5 角分的南側 (N159S) tile，跟主體不
#   重疊，硬塞進同一張畫布會讓 Stage 3 疊合暴增到快 15000x25000 像素、
#   直接把記憶體榨乾。先只處理主體，之後要兩塊都要再把這個拿掉即可。
TARGET_NAME_EXCLUDE_SUBSTRINGS = ["OFF-FIELD", "159S"]

# 背景拉平 (equalize_backgrounds) 圖論配對參數
# 每張切片只跟「bounding box 重疊面積最大」的前 K 個鄰居做背景比對，取代
# 原本兩兩全配對 (O(n^2))。K 之外還會另外跑一次連通性檢查，圖不連通時
# 自動從全部候選裡挑面積最大的邊補上，確保不會出現互相沒有背景約束的孤島。
BG_MATCH_K_NEIGHBORS = 20

# 跨波段對齊 (astroalign) 找星參數
ALIGNMENT_DETECT_SIGMA = 5.0          # 標準門檻 (背景之上幾個標準差)
ALIGNMENT_DETECT_SIGMA_RELAXED = 2.5  # 找不到星點時的寬容重試門檻
ALIGNMENT_FWHM_PIX = 3.0              # DAOStarFinder 星點 FWHM 估計值 (合成 WCS 畫布像素)
ALIGNMENT_MIN_SOURCES = 4             # 觸發 find_transform 所需最少星點數
ALIGNMENT_MAX_CONTROL_POINTS = 200    # 找星數量上限