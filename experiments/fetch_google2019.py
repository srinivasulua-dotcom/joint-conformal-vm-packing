"""Stream Google cluster-data 2019 (cell a) instance_usage and keep a deterministic sample.

Keeps instances with hash(collection_id, instance_index) % 20 == 0, and only
start_time, ids, average CPU and memory. Output: data/raw/google_a_iu_s5.parquet.

    python experiments/fetch_google2019.py --out data/raw
"""
import argparse
import os
import time
import urllib.request

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

BASE_U = "https://storage.googleapis.com/clusterdata_2019_a/instance_usage-{:012d}.parquet.gz"
BASE_E = "https://storage.googleapis.com/clusterdata_2019_a/instance_events-{:012d}.parquet.gz"

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/raw")
ap.add_argument("--shards", type=int, default=500)
ap.add_argument("--mod", type=int, default=20)
ap.add_argument("--table", choices=["usage", "events"], default="usage")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
tmp = os.path.join(a.out, "_shard.parquet")
parts_dir = os.path.join(a.out, "google_a_parts" if a.table == "usage" else "google_a_events")
BASE = BASE_U if a.table == "usage" else BASE_E
if a.table == "events":
    a.shards = 943
os.makedirs(parts_dir, exist_ok=True)
t0 = time.time()
for i in range(a.shards):
    dst = os.path.join(parts_dir, f"{i:03d}.parquet")
    if os.path.exists(dst):
        continue
    for attempt in range(5):
        try:
            urllib.request.urlretrieve(BASE.format(i), tmp)
            break
        except Exception as ex:  # transient network errors
            print("retry", i, ex, flush=True)
            time.sleep(5)
    cols = ["start_time", "collection_id", "instance_index", "machine_id", "average_usage"] if a.table == "usage" \
        else ["time", "type", "collection_id", "instance_index", "resource_request"]
    t = pq.read_table(tmp, columns=cols)
    cid = t["collection_id"].to_numpy()
    idx = t["instance_index"].to_numpy()
    keep = ((cid % 1_000_003) * 1009 + idx) % a.mod == 0
    t = t.filter(pa.array(keep))
    if a.table == "usage":
        au = t["average_usage"]
        out = pa.table({
            "start_time": t["start_time"], "collection_id": t["collection_id"],
            "instance_index": t["instance_index"], "machine_id": t["machine_id"],
            "cpu": pc.struct_field(au, "cpus"), "mem": pc.struct_field(au, "memory"),
        })
    else:
        rr = t["resource_request"]
        out = pa.table({
            "time": t["time"], "type": t["type"], "collection_id": t["collection_id"],
            "instance_index": t["instance_index"],
            "req_cpu": pc.struct_field(rr, "cpus"), "req_mem": pc.struct_field(rr, "memory"),
        })
    pq.write_table(out, dst)
    if i % 25 == 0:
        print(f"shard {i} kept {out.num_rows} rows, {time.time() - t0:.0f}s", flush=True)
os.remove(tmp)
print("done", flush=True)
