"""Stream Google cluster-data 2011 (clusterdata-2011-2) task usage and task events.

Keeps a deterministic 5% sample of tasks (hash of job id and task index) and the
columns needed: 5-minute mean CPU rate and canonical memory usage, and CPU and
memory requests. Parts are time-ordered (about 1.4 h each); parts 0-160 cover
the first ~9 days.

    python experiments/fetch_google2011.py --out data/raw/google2011 --last_part 160
"""
import argparse
import io
import os
import time
import urllib.request

import pandas as pd

BASE = "https://storage.googleapis.com/clusterdata-2011-2/{t}/part-{i:05d}-of-00500.csv.gz"
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/raw/google2011")
ap.add_argument("--first_part", type=int, default=0)
ap.add_argument("--last_part", type=int, default=160)
ap.add_argument("--mod", type=int, default=20)
a = ap.parse_args()

SPEC = {
    "task_usage": dict(usecols=[0, 2, 3, 5, 6], names=["start", "job", "task", "cpu", "mem"]),
    "task_events": dict(usecols=[0, 2, 3, 5, 9, 10], names=["time", "job", "task", "etype", "req_cpu", "req_mem"]),
}
t0 = time.time()
for table, spec in SPEC.items():
    od = os.path.join(a.out, table)
    os.makedirs(od, exist_ok=True)
    for i in range(a.first_part, a.last_part + 1):
        dst = os.path.join(od, f"{i:03d}.parquet")
        if os.path.exists(dst):
            continue
        for attempt in range(5):
            try:
                raw = urllib.request.urlopen(BASE.format(t=table, i=i), timeout=120).read()
                break
            except Exception as ex:
                print("retry", table, i, ex, flush=True)
                time.sleep(5)
        df = pd.read_csv(io.BytesIO(raw), compression="gzip", header=None, usecols=spec["usecols"])
        df.columns = spec["names"]
        keep = ((df.job % 1_000_003) * 1009 + df.task) % a.mod == 0
        df[keep].to_parquet(dst)
        if i % 20 == 0:
            print(f"{table} part {i}: kept {keep.sum()} rows, {time.time() - t0:.0f}s", flush=True)
print("done", flush=True)
