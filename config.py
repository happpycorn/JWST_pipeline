"""所有望遠鏡共用的路徑與執行緒數。望遠鏡自己的設定在 telescopes/ 底下。"""

import os
import sys
from pathlib import Path

# ==========================================
# 📂 路徑與目錄設定
# ==========================================
# 依作業系統提供預設路徑，亦可用環境變數覆寫：
# ASTRO_ROOT / ASTRO_ARCHIVE / STARNET_DIR / GRAXPERT
# PIPE_ROOT 優先於 ASTRO_ROOT，用來暫時換一個資料根目錄（例如回歸測試）。
if sys.platform == "darwin":
    _DEFAULT_ROOT = Path("/Users/corn/Documents/Siril")
    _DEFAULT_ARCHIVE = Path("/Volumes/Corn's_Disk/Astrophotography")
    _DEFAULT_STARNET = _DEFAULT_ROOT / "StarNetv2CLI_MacOS"
else:
    # 觀測資料的工作目錄。使用者要求觀測資料放在 C 槽；Terzan 5 那次因為推估
    # 要 1.1 TB、當時 C 槽只剩 829 GiB 而暫時改到 D 槽，那是講好的一次性例外，
    # 現在已經跑完並改回來了。
    #
    # 單一目標很容易吃掉幾百 GB (實測原始檔會膨脹約 6 倍：NGC 6528 的 33.8 GiB
    # 變成 203 GiB)。之後再遇到 C 槽放不下的目標，先把數字攤開來讓使用者決定
    # 要清理、要拿掉某個濾鏡、還是別的做法，不要自作主張改這個路徑。
    #
    # ⚠️ 目標資料夾直接放在這層 (跟 CRDS_cache、stpsf_data 並列)，不要再多包一層
    # 容器目錄。
    _DEFAULT_ROOT = Path("/mnt/c/Users/happp/Documents/Astronomy")
    # 做完的目標搬到這裡，規則寫在這個資料夾的 00_LAYOUT.md：先目標，再資料來源。
    _DEFAULT_ARCHIVE = Path("/mnt/d/Astronomy")
    # StarNet v2 的 Windows 命令列版。
    _DEFAULT_STARNET = Path("/mnt/c/Users/happp/Documents/StarNetv2CLI_Win")

ROOT_DIR = Path(
    os.environ.get("PIPE_ROOT") or os.environ.get("ASTRO_ROOT") or _DEFAULT_ROOT
).expanduser()

ARCHIVE_DIR = Path(os.environ.get("ASTRO_ARCHIVE") or _DEFAULT_ARCHIVE).expanduser()

STARNET_DIR = Path(os.environ.get("STARNET_DIR") or _DEFAULT_STARNET).expanduser()
# GraXpert 的啟動腳本。
GRAXPERT = Path(
    os.environ.get("GRAXPERT") or (Path.home() / "tools" / "graxpert" / "run.sh")
).expanduser()


def target_folder(place):
    """依 '目標/來源' 找資料夾：進行中的在 ROOT_DIR/目標，做完的在 ARCHIVE_DIR。"""
    active = ROOT_DIR / Path(place).parts[0]
    found = active if active.is_dir() else ARCHIVE_DIR / place
    if not found.is_dir():
        raise FileNotFoundError(f"找不到 {active} 或 {found}")
    return found


# ==========================================
# 🚀 系統與效能設定
# ==========================================
# 控制 OpenMP 和 OpenBLAS 的執行緒數量，避免吃光 CPU
MAX_THREADS = "8"
os.environ["OMP_NUM_THREADS"] = MAX_THREADS
os.environ["OPENBLAS_NUM_THREADS"] = MAX_THREADS

# STPSF (原 WebbPSF) 的環境與 129 MB 參考資料。它要求 numpy<2.4.0，和 jwst_env 衝突，
# 所以裝在自己的虛擬環境，以子行程呼叫、靠 FITS 檔當介面。
STPSF_PYTHON = Path(__file__).parent / "stpsf_env" / "bin" / "python"
STPSF_DATA = ROOT_DIR / "stpsf_data" / "stpsf-data"
