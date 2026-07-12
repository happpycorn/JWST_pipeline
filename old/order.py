from tqdm import tqdm
from old.JWSTProcessor import runPipeline
from old.register import run_alignment

target = "SN2024ggi"

tasks = [
    {"inst": "MIRI/IMAGE", "filt": "F1000W"},
    {"inst": "MIRI/IMAGE", "filt": "F1130W"},
    {"inst": "MIRI/IMAGE", "filt": "F1280W"},
    {"inst": "MIRI/IMAGE", "filt": "F1500W"},
    {"inst": "MIRI/IMAGE", "filt": "F1800W"},
    {"inst": "MIRI/IMAGE", "filt": "F2100W"},
    {"inst": "MIRI/IMAGE", "filt": "F2550W"},
    {"inst": "MIRI/IMAGE", "filt": "F560W"},
    {"inst": "MIRI/IMAGE", "filt": "F770W"},
]

print("🚀 啟動 JWST 批次管線...")

for task in tqdm(tasks, desc="🎯 總任務進度", position=0):
    success = runPipeline(target, task["inst"], task["filt"])# , proposal_id="06678")

run_alignment(target)

print("\n✨ 全部任務執行完畢！")