from D2S import d2s_pipeline

tasks = [
    {"target": "NGC4781", "inst": "NIRCAM/IMAGE", "filt": "F150W"},
    {"target": "NGC4781", "inst": "NIRCAM/IMAGE", "filt": "F187N"},
    {"target": "NGC4781", "inst": "NIRCAM/IMAGE", "filt": "F300M"},
    {"target": "NGC4781", "inst": "NIRCAM/IMAGE", "filt": "F335M"},
    {"target": "NGC4781", "inst": "MIRI/IMAGE", "filt": "F770W"},
    {"target": "NGC4781", "inst": "MIRI/IMAGE", "filt": "F2100W"},
]

for task in tasks: d2s_pipeline(task["target"], task["inst"], task["filt"])
    
print("Finish")