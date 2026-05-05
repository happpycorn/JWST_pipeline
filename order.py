from tqdm import tqdm
from JWSTProcessor import runPipeline
from register import run_alignment

target = "L483"

tasks = [
    # {"inst": "NIRCAM/IMAGE", "filt": "F115W"},
    # {"inst": "NIRCAM/IMAGE", "filt": "F187N"},
    # {"inst": "NIRCAM/IMAGE", "filt": "F200W"},
    # {"inst": "NIRCAM/IMAGE", "filt": "F335M"},
    # {"inst": "NIRCAM/IMAGE", "filt": "F444W"},
    # {"inst": "NIRCAM/IMAGE", "filt": "F444W;F470N"},
    # {"inst": "MIRI/IMAGE", "filt": "F1000W"},
    # {"inst": "MIRI/IMAGE", "filt": "F560W"},
    # {"inst": "MIRI/IMAGE", "filt": "F770W"},
]

print("🚀 啟動 JWST 批次管線...")

for task in tqdm(tasks, desc="🎯 總任務進度", position=0):
    success = runPipeline(target, task["inst"], task["filt"])

run_alignment(target)

print("\n✨ 全部任務執行完畢！")