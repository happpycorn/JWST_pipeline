from tqdm import tqdm
from JWSTProcessor import runPipeline
from register import run_alignment

target = "SN 2023ixf"

tasks = [
    # {"target": "SN 2023ixf", "inst": "MIRI/IMAGE", "filt": "F1000W"},
    # {"target": "SN 2023ixf", "inst": "MIRI/IMAGE", "filt": "F1130W"},
    # {"target": "SN 2023ixf", "inst": "MIRI/IMAGE", "filt": "F1280W"},
    # {"target": "SN 2023ixf", "inst": "MIRI/IMAGE", "filt": "F1500W"},
    # {"target": "SN 2023ixf", "inst": "MIRI/IMAGE", "filt": "F1800W"},
    # {"target": "SN 2023ixf", "inst": "MIRI/IMAGE", "filt": "F2100W"},
    # {"target": "SN 2023ixf", "inst": "MIRI/IMAGE", "filt": "F2550W"},
    # {"target": "SN 2023ixf", "inst": "MIRI/IMAGE", "filt": "F560W"},
    # {"target": "SN 2023ixf", "inst": "MIRI/IMAGE", "filt": "F770W"},
    {"target": "SN 2023ixf", "inst": "NIRCAM/IMAGE", "filt": "F090W"},
    {"target": "SN 2023ixf", "inst": "NIRCAM/IMAGE", "filt": "F115W"},
    {"target": "SN 2023ixf", "inst": "NIRCAM/IMAGE", "filt": "F187N"},
    {"target": "SN 2023ixf", "inst": "NIRCAM/IMAGE", "filt": "F200W"},
    {"target": "SN 2023ixf", "inst": "NIRCAM/IMAGE", "filt": "F300M"},
    {"target": "SN 2023ixf", "inst": "NIRCAM/IMAGE", "filt": "F335M"},
    {"target": "SN 2023ixf", "inst": "NIRCAM/IMAGE", "filt": "F360M"},
    {"target": "SN 2023ixf", "inst": "NIRCAM/IMAGE", "filt": "F444W"},
]

print("🚀 啟動 JWST 批次管線...")

for task in tqdm(tasks, desc="🎯 總任務進度", position=0):
    success = runPipeline(target, task["inst"], task["filt"])

run_alignment(target)

print("\n✨ 全部任務執行完畢！")