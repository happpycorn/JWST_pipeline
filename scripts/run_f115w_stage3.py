"""
只跑 F115W 的 Stage 3 疊合 (資料已經下載完、Stage 1&2 與 TweakReg 也都跑過了)。

用途：驗證改寫後的疊合引擎能在這台 11GB RAM 的機器上把一整個波段跑完。
確認沒問題之後，正常流程還是走 `python main.py`。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ⚠️ 必須排在所有 core.* 之前：config 會設定 CRDS_PATH / CRDS_SERVER_URL，
# 而 crds 是在 import 當下就讀走環境變數的。詳見 config.py 裡的說明。
import config  # noqa: F401

from core.mosaic import run_stage_3

TARGET = "Proposal 5114"
TASK = {"proposal_id": "5114", "instrument": "NIRCAM/IMAGE", "filter": "F115W"}

if __name__ == "__main__":
    print(f"🧩 只跑 {TARGET} / {TASK['filter']} 的 Stage 3")
    run_stage_3(TARGET, TASK)
    print("🎉 完成")
