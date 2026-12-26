from pathlib import Path
import os

# ==========================================
# 📂 路徑與目錄設定
# ==========================================
# 觀測資料的工作目錄。使用者要求觀測資料放在 C 槽；Terzan 5 那次因為推估
# 要 1.1 TB、當時 C 槽只剩 829 GiB 而暫時改到 D 槽，那是講好的一次性例外，
# 現在已經跑完並改回來了。
#
# 單一目標很容易吃掉幾百 GB (實測原始檔會膨脹約 6 倍：NGC 6528 的 33.8 GiB
# 變成 203 GiB)。之後再遇到 C 槽放不下的目標，先把數字攤開來讓使用者決定
# 要清理、要拿掉某個濾鏡、還是別的做法，不要自作主張改這個路徑。
#
# ⚠️ 目標資料夾直接放在這層 (跟 CRDS_cache、stpsf_data 並列)，不要再多包一層
# 容器目錄。D 槽那邊的 /mnt/d/Processed_JWST_Data 需要容器是因為它在磁碟根
# 目錄，這裡 Documents/JWST 本身就是容器了。
ROOT_DIR = Path("/mnt/c/Users/happp/Documents/JWST")

# 做完的目標搬到這裡，規則寫在這個資料夾的 00_LAYOUT.md：先目標，再資料來源。
ARCHIVE_DIR = Path("/mnt/d/Astronomy")

# StarNet v2 的 Windows 命令列版。
STARNET_DIR = Path("/mnt/c/Users/happp/Documents/StarNetv2CLI_Win")
# GraXpert 的啟動腳本。
GRAXPERT = Path.home() / "tools" / "graxpert" / "run.sh"


def target_folder(place):
    """依 '目標/來源' 找資料夾：進行中的在 ROOT_DIR/目標，做完的在 ARCHIVE_DIR。"""
    active = ROOT_DIR / Path(place).parts[0]
    found = active if active.is_dir() else ARCHIVE_DIR / place
    if not found.is_dir():
        raise FileNotFoundError(f"找不到 {active} 或 {found}")
    return found


# 參考資料跟觀測目標無關，刻意跟 ROOT_DIR 脫鉤。CRDS 快取 91 GB，重新下載要很久。
CRDS_DIR = ARCHIVE_DIR / "_Reference" / "CRDS_cache"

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
os.environ.setdefault("CRDS_PATH", str(CRDS_DIR))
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
# UID 隔離是必要的：同一台 WSL 曾由 root 跑過管線，留下 root:root 的共用
# /tmp/jwst_*，後續一般帳號會在 np.memmap 建檔時得到 PermissionError。
_TMP_UID = getattr(os, "getuid", lambda: "user")()
LOCAL_TMP_ROOT = Path("/tmp") / f"jwst_uid{_TMP_UID}"
COADD_TMP_DIR = LOCAL_TMP_ROOT / "coadd"

# Stage 6 (PCA) 的暫存，跟上面同樣的理由放在原生 ext4：三個主成分的輸出各約
# 970 MB，總共 2.9 GB，用 np.memmap 逐塊寫進來、全部填完才轉存成 FITS。
PCA_TMP_DIR = LOCAL_TMP_ROOT / "pca"

# PCA 每次處理幾列。15 個波段 × 242 Mpix × float64 = 29 GB，一次載不進 11GB
# 的記憶體，所以協方差累加與投影都是逐橫帶做。100 列時單帶約 15 × 100 ×
# 14959 × 8 B = 180 MB，加上遮罩與暫存還有很大餘裕。
PCA_CHUNK_ROWS = 100

# core/nmf.py (Spectral-Smooth NMF 解混) 的暫存與分塊列數，理由跟上面 PCA 的
# 兩項一樣：暫存要放原生 ext4，分塊是為了大畫布塞不進 11GB 記憶體。NMF 波段
# 數通常比 PCA 少 (只挑幾個有物理意義的濾鏡)，所以沿用同一個列數預設也夠用。
NMF_TMP_DIR = LOCAL_TMP_ROOT / "nmf"
NMF_CHUNK_ROWS = 200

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

# Richardson-Lucy 對 PSF 與迭代次數很敏感，容易產生振鈴或不自然的尖峰，
# 因此主管線預設不自動執行。需要時可用 scripts/run_deconv.py 個別測試。
DECONV_ENABLED = False

# Richardson-Lucy 的迭代次數。
#
# 判斷標準不是「看起來銳不銳利」，而是「解出來的星點寬度有沒有低於 PSF 本身」
# —— 物理上不可能解析得比 PSF 細，FWHM 掉到 PSF FWHM 以下就代表 RL 只是把流量
# 擠成尖峰了。
#
# NGC 6528 F115W 實測 (理論 PSF FWHM 1.954 px、原圖星點 2.257 px)：
#
#   迭代    FWHM     vs PSF    峰值倍率
#     3    2.257     1.155      1.37x
#     5    2.106     1.077      1.99x     ← 最後一個仍比 PSF 寬的設定
#     8    1.954     1.000      2.66x
#    15    1.954     1.000      3.42x     ← FWHM 不再下降，峰值卻繼續爬
#
# 8 次之後 FWHM 就到底了，多出來的迭代沒換到解析度、只在堆高峰值。原圖本來就
# 只比理論 PSF 寬 16%，可修的模糊不多，所以次數要保守。
# 實測 NGC 6528 F115W 的「黑眼圈」(亮星周圍的負環)，以背景雜訊為單位量環的
# 最低點 —— 不能除以峰值，峰值本身會被放大好幾倍、把環稀釋掉：
#
#   迭代   環最低(σ)   峰值倍率
#     0      -1.52      1.00     ← 原圖基準
#     2      -1.41      1.02     沒比原圖差，但也幾乎沒銳化
#     3      -2.14      1.43     ← 目前採用
#     5      -3.33      2.01     肉眼可見的黑眼圈
#    15      -4.05      3.31
#
# 換經驗 PSF 沒有幫助：擁擠星團的星點切片會混進鄰星，量出來的 PSF 外翼/峰值
# 達 6.8e-3 (警戒線 1e-3 的 7 倍)，3 次就已經是 -3.21σ，比理論 PSF 更差。
DECONV_ITERATIONS = 3

# PSF 核心的邊長 (像素，會取奇數) 與計算時的視場 (角秒)。
DECONV_PSF_SIZE = 33
DECONV_PSF_FOV = 4.0

# ==========================================
# 波段完成後的中繼檔清理
# ==========================================
# 一個目標的中繼檔很容易吃掉幾百 GB (NGC 6528 的 33.8 GiB 原始檔膨脹成 203 GiB)，
# 而其中大部分跑完就用不到了。保留策略見 core/cleanup.py 的說明：關鍵是
# 04_stage3 的 _tweakreg.fits 一定要留 —— 背景匹配 (equalize_backgrounds) 直接
# 讀它，而且有它在，run_stage_3 重跑時會跳過 TweakReg，03_stage2 的 cal 檔就
# 沒有保留價值了。
CLEANUP_AFTER_BAND = True

# 保留幾個 amp 切片當樣本，供 1/f 除噪與 Background2D 的參數測試用。取等間隔
# 而不是前 N 個，才不會全部來自同一次曝光的同一顆偵測器。
CLEANUP_KEEP_AMP_SAMPLES = 24

# 真的執行刪除前先看一遍。True 時只列出會刪什麼、不動手。
CLEANUP_DRY_RUN = True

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

# MAST 查詢失敗後的重試間隔 (秒)，每次重試會再乘上次數逐步拉長。
# 查詢跟下載一樣需要重試：實測遇過 MAST 後端資料庫故障
# (RemoteServiceError: Cannot open database "CAOMv240" ... Login failed)，
# 原本這個例外會炸穿 main.py，害還沒輪到的波段全部沒跑。伺服器端的瞬時
# 問題不該終結整批任務，重試用完就跳過這個波段、繼續下一個。
QUERY_RETRY_WAIT_SEC = 30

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

# 上面那個階梯只在 Background2D「拋例外」時往下一級放寬，但實測發現一種更
# 隱蔽的失敗模式：exclude_percentile 太嚴時，64 個方格裡可能只有 2、3 個
# 真正合格 (其餘因為遮罩比例超標被排除)，Background2D 不會報錯，而是直接
# 拿那 2、3 個方格內插出一張幾乎完全平坦的背景圖 (Terzan 5 F115W 某張切片
# 實測：64 格裡只有 2 格合格，內插出的背景從 1.613 到 1.616，波動不到
# 0.2%；同一片天區另一張曝光正常擬合的結果卻是 1.27~10.65，波動幅度差了
# 快一個量級)。這張假背景後續會拿去算逐行 1/f offset，背景估太低會讓每一列都被
# 過度扣減，整張圖最終背景貼近 0，Stage 3 事後要用 -5~-8 的巨大 offset 硬拉
# 回來也拉不乾淨。
#
# 修法：Background2D 成功後，額外檢查「真正合格 (未被排除) 的方格比例」，
# 低於這個門檻就視同失敗、繼續往下一級 exclude_percentile 升級，不能只看
# 有沒有拋例外。門檻抓 0.3：實測過的異常案例是 0.016~0.031 (只有 1-2 格
# 合格)，正常案例是 0.797~0.922，中間有很大的安全margin。
MIN_VALID_BOX_FRAC = 0.3

# 逐行 1/f 修正的兩個參數。這一步是「疊在官方 refpix 之上的額外修正」——
# Detector1Pipeline 的 refpix 步驟已經用不感光的參考像素做過 1/f 修正了
# (rate 檔頭 S_REFPIX=COMPLETE)，我們這步是再補一層。實測發現原本的做法
# 在多數切片上是淨傷害。
#
# DESTRIPE_STRIPE_THRESHOLD：先量殘留條紋，低於門檻就整段跳過，讓 refpix
# 的結果原樣通過。指標是【無量綱】比值 = 逐列中位數的相鄰差 MAD ÷ 純雜訊
# 下該有的相鄰差 (見 _measure_row_striping)。1.0 代表逐列抖動跟純雜訊一樣、
# 沒有真條紋；數值越大條紋越強。
#
# ⚠️ 這個指標一定要正規化。前一版用的是原始 MAD、門檻 0.070，那是在
# Terzan 5 (15.6 ks 深曝光、球狀星團核心) 校準的，換到 NGC 5134 (0.2 ks
# 快照、星系視野) 就整個失準：Terzan 5 的原始 MAD 落在 0.013~0.367 有明顯
# 雙峰，0.070 剛好切在谷底；NGC 5134 卻只有 0.047~0.076，0.070 切進分佈
# 內部、只挑掉最上面 17%，大量真的有條紋的切片被跳過，成品條紋一眼可見。
#
# 門檻 1.5 是直接在 NGC 5134 的 128 個切片上校準的 (F150W+F200W，每片都跑
# 「做」與「不做」兩種再比對)：
#   比值 <1.5  (33 片)：過扣 0.393%->0.759% 近乎翻倍，做了不划算
#   比值 1.5~2 (20 片)：過扣 0.083%->0.036% 反而變好，條紋 1.71->0.57
#   比值 >2    (75 片)：過扣 0.000%->0.000% 零代價，條紋降到約三分之一
# 分界非常乾淨。這個門檻會對約 74% 的切片動手 (舊的絕對門檻只有 17%)。
DESTRIPE_STRIPE_THRESHOLD = 1.5

# DESTRIPE_ROW_PERCENTILE：逐行 offset 的估計量。星光汙染是單邊的 (只會
# 讓數值變高)，中位數剛好坐在汙染開始生效的位置，20 百分位則坐在汙染咬到
# 之前。它引入的系統性低估對所有列一致，只是把整張圖墊低一個常數，Stage 3
# 的背景配對會吸收掉。實測 median->pct20 讓過扣平均面積 0.292->0.119。
DESTRIPE_ROW_PERCENTILE = 20.0

# 選擇逐行 offset 估計量的門檻。汙染指標 = (中位數 − 偏差校正後的低百分位)/σ，
# 量的是「中位數被單邊汙染往上推了多少個 σ」。指標高於門檻才改用低百分位。
#
# 為什麼需要這個判斷：兩種估計量各有適用場合，先前把單一目標的結論當通則是
# 錯的。
#   Terzan 5 (球狀星團核心)：亮星的延伸外翼每個像素只比天空高 1~2σ，3σ 逐像素
#     遮罩按定義遮不住，混進逐列中位數把它推高 → median 過扣面積 0.292%，
#     換 pct20 降到 0.119%。
#   NGC 5134 (星系)：視野不擁擠，過扣對所有估計量都只有 0.000~0.008%，pct20
#     存在的理由消失，只剩它的代價 —— 低估量正比於該列 σ，而星系讓 σ 在單一
#     切片內從 0.14 變到 0.645，於是生出跟星系形狀相關的梯度，拼接處露出階梯。
#     實測 median 三個指標全勝：過扣 0.002 vs 0.008、條紋 0.31 vs 0.88、
#     offset 與 σ 的相關 +0.051 vs −0.103。
#
# ⚠️ 門檻 0.05 只驗證過「乾淨」那一側。NGC 5134 的 128 個切片全部落在
# −0.079~+0.001，即使遮罩比例高達 16% 也一樣 (指標量的是分佈偏斜，星系的
# 平滑延展光不會造成偏斜，點源的外翼才會 —— 所以它對「遮罩多寡」不敏感是
# 正確行為，相關係數只有 −0.115)。但 Terzan 5 的資料已刪除，**指標在真正
# 擁擠的星場會不會正確地超過門檻，沒有實測過**。回到那類目標時，先看檔頭的
# DSTRPCON 與 DSTRPEST 確認選對了估計量。
DESTRIPE_CONTAM_THRESHOLD = 0.05

# 逐列 offset 沿 y 的高通窗口 (列數，0 或 1 代表關閉)。
#
# 逐列統計分不出「這一列亮是因為 1/f offset」還是「因為延展天體在這裡比較
# 亮」—— SigmaClip 遮的是離群值，遮不到平滑的星系/星雲。NGC 5134 實測逐列
# offset 與該列亮度的相關高達 +0.72，等於一列一列把星系的光扣掉；每個 amp
# 切片扣掉的量不同，拼起來就成了背景上的矩形階梯 (使用者形容「背景完全不
# 平」)。實測天空起伏標準差從不做 destriping 的 26.3% 惡化到 47.4%。
#
# 但完全不做也不行，1/f 條紋會很明顯。解法是利用兩者在 y 方向的頻率差異：
# 1/f 列與列之間不相關 (高頻)，延展天體高度相關 (低頻)，對逐列 offset 序列
# 做高通就能分離。
#
# 窗口大小的取捨 (NGC 5134 F150W 實測，括號內為 1/f 訊號保留率)：
#   關閉  相關 0.721   列間跳動 0.0606 (基準)
#   w3    相關 0.212   列間跳動 0.0425 (70%)  ← 解耦最好但削掉三成 1/f
#   w5    相關 0.272   列間跳動 0.0558 (92%)
#   w7    相關 0.299   列間跳動 0.0594 (98%)  ← 採用
#   w9    相關 0.317   列間跳動 0.0610 (100%)
# 窗口越小越能濾掉星系，但 1/f 本身就是列間變化，窗口太小會連它一起濾掉。
#
# ⚠️ 這只是部分解，殘留相關約 0.30 代表仍有星系被扣掉。緊緻目標 (球狀星團)
# 沒有這個問題，高通對它們的代價也很小 (只損失沿 y 緩慢漂移的 1/f，而那本來
# 就由 Stage 3 的背景配對負責)。
DESTRIPE_HIGHPASS_ROWS = 0   # 關閉。實測 L483 F115W 全波段 A/B：高通反而在成品上引入
                             # 明顯縱向 banding (低頻列 offset 其實在移除真實的緩慢 1/f
                             # 漂移，濾掉它每個 amp 就殘留不同的縱向梯度，Stage 3 背景配對
                             # 只給純量、修不掉片內縱向梯度)。逐切片 offset↔亮度相關這個
                             # proxy 說高通好，但成品圖說 baseline 好 —— 以成品為準。

# Stage 3.5 (core/skyloop.py)：一列至少要有這麼多可用像素，才拿它算 offset。
# 不足的列用鄰列內插補回來 —— 1/f 沿 y 是連續的，內插遠比整列不修正好。
SKYLOOP_MIN_ROW_PIX = 20

# ============ 1/f 去條紋的標準堆疊 (L483 調查後定案，2026-09-07) ============
# 三層，全部不吃星雲、不製造結構缺陷。完整推導見 NOTES.md。
#
# 1) refpix 用 SIRS：Detector1 的 refpix 從預設 "median" 換成 "sirs"
#    (Simple Improved Reference Subtraction)。只碰光路外的參考像素，結構上
#    不可能吃星雲，實測比 median 在源頭多扣 ~26% 的殘留 1/f。參考檔 sirskernel
#    CRDS 快取已有。
REFPIX_ALGORITHM = "sirs"
#
# 2) 關閉舊的 Stage-1 逐列 destriping (core/pipeline12._destripe_single_amp_1f)。
#    它是官方 image1overf / clean_flicker_noise 的手工版，對延展發射會過扣
#    (「fuller fields are left oversubtracted」是 STScI 自己記的已知侷限)。
#    改由 Stage 3.5 的 self-blur 取代。
DESTRIPE_STAGE1_ENABLED = False
#
# 3) Stage 3.5 self-blur (core/destripe_selfblur.py)：Stage 3 疊完後，把每個
#    detector 的 4 個 amp 拼回整張、用「自身的 2D 高斯模糊」當平滑場景模型
#    (雙邊、零 PSF/配準 mismatch)，殘差逐列中位數 = 高頻 1/f，全寬扣掉、拆回、
#    重疊。SIGMA 設條紋寬度的截止：越大收越寬的條紋，但太大會開始吃 ~同尺度的
#    星雲。實測 σ64 收 83% 又幾乎不吃 (單張 corr 0.40→0.43)。~500px 的殘留寬
#    起伏是 1/f 與星雲尺度重疊的根本極限，留給 Siril 後製。
SELFBLUR_ENABLED = True
SELFBLUR_SIGMA = 64.0
SELFBLUR_MIN_ROW_PIX = 30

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

# Terzan 5 專用：整個 mosaic 沿 Dec 方向其實是三塊互不相連的 dither 群，只有
# 中間那塊蓋到星團核心，上下兩塊使用者確認不會用到、之後會直接裁掉。與其
# 花時間跑完整段 Stage 1&2/3 才裁切，不如從曝光層級就跳過不相關的檔案——
# 用 F115W 量過：中間帶以外的曝光佔比 F115W/F277W 各 50%、F200W/F356W 各
# 28.6%，全部跳過不處理。範圍是拿 F115W 疊合成品的 WCS，把 block-median
# 圖上中間那塊的像素 y 範圍 [5200,10400] 換算回 Dec 得到的。
# 之後如果要處理別的目標，記得把這個設回 None (代表不裁切)。
#
# ⚠️ 這是「目標專屬」設定，換目標一定要重設。範圍不對的話不是少處理幾張，
# 而是【每一個曝光都會被濾掉、一張圖都跑不出來】—— NGC 5134 在 Dec -21.13，
# 整個落在 Terzan 5 那個範圍外。
# Terzan 5 用過的值 (要回去重跑時貼回來)：(-24.80403, -24.75969)
CROP_DEC_RANGE = None

# jw05502004001 這個 visit 的 nrcb1 + nrcb3 背景擬合異常 (原始 20th 百分位
# 貼近 0，比同區其他 visit 低了一整個量級)，Stage 3 的圖論修正給了全場最大
# 的修正 offset (-3~-8，其他張大多 ±1~2 之間) 也沒能完全拉平，疊合成品上
# 還留著一塊明顯比周圍亮 4 倍、雜訊高 6 倍的斑塊，而且剛好蓋到星團核心。
# 特別查過同一個 visit 的其他 6 個偵測器 (nrca1-4、nrcb2、nrcb4)，offset
# 都在正常範圍 (max|off|<2.2)，只有 nrcb1/nrcb3 這兩個異常——不是整個 visit
# 壞掉，只排除這兩個偵測器，其他 6 個保留。核心區還有另外 2 個 visit 覆蓋
# nrcb1/nrcb3 這個位置，直接排除比深究 Stage 1&2 哪裡沒擬合好更省事。
# 每個元素是一組「檔名要同時包含這些子字串才算命中」的 pattern。
# 詳見 NOTES.md。
#
# ⚠️ 同樣是「目標專屬」設定，換目標要清空。留著雖然不會誤刪別的目標的檔案
# (觀測 ID 對不上就不會命中)，但把別人的髒資料清單帶著走沒有意義。
# Terzan 5 用過的值：[("jw05502004001","nrcb1"), ("jw05502004001","nrcb3")]
EXCLUDE_FILE_PATTERNS = []

# 背景拉平 (equalize_backgrounds) 圖論配對參數
# 每張切片只跟「bounding box 重疊面積最大」的前 K 個鄰居做背景比對，取代
# 原本兩兩全配對 (O(n^2))。K 之外還會另外跑一次連通性檢查，圖不連通時
# 自動從全部候選裡挑面積最大的邊補上，確保不會出現互相沒有背景約束的孤島。
BG_MATCH_K_NEIGHBORS = 20

# 重疊區背景差值的統計量：仿官方 jwst.skymatch 預設用的 mode (直方圖峰值)
# 取代原本的 median。在 Terzan 5 F277W 上實測比較過 (compare_bg_stat.py)：
# 281 組真實重疊配對裡 279 組差異超過 0.001，最小平方解出後的自洽殘差
# median 法 0.0956、mode 法 0.0725 (低 24%)——重疊區只要混進一點瀰漫星光，
# median 就會被拖著偏移，mode 咬住真正的天空底噪比較準。nclip/lsig/usig/
# binwidth 直接沿用官方 SkyStats 的預設值。
BG_MATCH_STAT_NCLIP = 5
BG_MATCH_STAT_LSIGMA = 4.0
BG_MATCH_STAT_USIGMA = 4.0
BG_MATCH_STAT_BINWIDTH = 0.1

# 跨波段對齊。Stage 3 已經用 Gaia 做過絕對 WCS 對齊，跨波段階段的必要工作
# 只是重投影到同一張畫布。不同濾鏡的亮結未必是同一批物理天體，因此
# astroalign 不再預設啟用；要做診斷實驗時由命令列明確打開，且仍須通過下面
# 的幾何 sanity checks。
ALIGNMENT_REFINE_ENABLED = False
ALIGNMENT_DETECT_SIGMA = 5.0          # 標準門檻 (背景之上幾個標準差)
ALIGNMENT_DETECT_SIGMA_RELAXED = 2.5  # 找不到星點時的寬容重試門檻
ALIGNMENT_FWHM_PIX = 3.0              # DAOStarFinder 星點 FWHM 估計值 (合成 WCS 畫布像素)
ALIGNMENT_MIN_SOURCES = 4             # 觸發 find_transform 所需最少星點數
ALIGNMENT_MAX_CONTROL_POINTS = 200    # 找星數量上限

# WCS 投影後理論上只應剩下很小的殘差。astroalign 回傳的是含旋轉/尺度的完整
# similarity transform，不能只看 translation 欄位；程式會量變換在畫布中心與
# 四角造成的實際位移，任何一項超標就拒絕套用、退回純 WCS 投影。
ALIGNMENT_MAX_DISPLACEMENT_PIX = 3.0
ALIGNMENT_MAX_ROTATION_DEG = 0.10
ALIGNMENT_MAX_SCALE_FRAC = 0.002
ALIGNMENT_MAX_MATCH_RMS_PIX = 1.0

# 對齊畫布外保留 NaN，讓下游能區分「沒有觀測」與「真實零通量」。另會在
# aligned FITS 裡寫入壓縮的 FOOTPRINT extension，供不方便處理 NaN 的工具使用。
ALIGNMENT_PRESERVE_NAN = True
