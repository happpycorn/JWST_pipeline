from D2S import d2s_pipeline

tasks = [
    # {"target": "NGC0685", "inst": "NIRCAM/IMAGE", "filt": "F150W"},
    {"target": "NGC0685", "inst": "NIRCAM/IMAGE", "filt": "F187N"},
    {"target": "NGC0685", "inst": "NIRCAM/IMAGE", "filt": "F300M"},
    {"target": "NGC0685", "inst": "NIRCAM/IMAGE", "filt": "F335M"},
    {"target": "NGC0685", "inst": "MIRI/IMAGE", "filt": "F770W"},
    {"target": "NGC0685", "inst": "MIRI/IMAGE", "filt": "F2100W"},
]

for task in tasks: d2s_pipeline(task["target"], task["inst"], task["filt"])
    
print("Finish")