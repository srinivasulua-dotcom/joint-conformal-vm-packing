"""Stream Google cluster-data 2019 (cell a) and keep a deterministic sample.

instance_usage is split into 12,085 shards of ~36 MB, and every shard covers the
whole month, so a complete usage series of any instance needs all shards. This
script streams them in parallel, keeps instances with
hash(collection_id, instance_index) % mod == 0 and rows whose start time falls in
[day_lo, day_hi), and writes one small parquet part per shard. It resumes: parts
that exist are skipped.

    python experiments/fetch_google2019.py --out data/raw --workers 4
    python experiments/fetch_google2019.py --out data/raw --table events
"""
import argparse
import os
import time
import urllib.request
from multiprocessing import Pool

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

BASE = {"usage": "https://storage.googleapis.com/clusterdata_2019_a/instance_usage-{:012d}.parquet.gz",
        "events": "https://storage.googleapis.com/clusterdata_2019_a/instance_events-{:012d}.parquet.gz"}
NSHARDS = {"usage": 12085, "events": 943}
DAY_US = 86_400_000_000

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/raw")
ap.add_argument("--table", choices=["usage", "events"], default="usage")
ap.add_argument("--mod", type=int, default=20)
ap.add_argument("--day_lo", type=float, default=1)
ap.add_argument("--day_hi", type=float, default=9)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--first", type=int, default=0)
ap.add_argument("--last", type=int, default=None)
a = ap.parse_args()
parts_dir = os.path.join(a.out, "google_a_full" if a.table == "usage" else "google_a_events")
os.makedirs(parts_dir, exist_ok=True)


def one(i):
    dst = os.path.join(parts_dir, f"{i:05d}.parquet")
    if os.path.exists(dst):
        return i, -1
    tmp = os.path.join(parts_dir, f"_tmp{i}.gz")
    for attempt in range(6):
        try:
            urllib.request.urlretrieve(BASE[a.table].format(i), tmp)
            break
        except Exception as ex:  # transient network errors
            print("retry", i, ex, flush=True)
            time.sleep(5 * (attempt + 1))
    else:
        return i, -2
    cols = ["start_time", "collection_id", "instance_index", "machine_id", "average_usage"] if a.table == "usage" \
        else ["time", "type", "collection_id", "instance_index", "resource_request"]
    t = pq.read_table(tmp, columns=cols)
    os.remove(tmp)
    cid = t["collection_id"].to_numpy()
    idx = t["instance_index"].to_numpy()
    keep = ((cid % 1_000_003) * 1009 + idx) % a.mod == 0
    if a.table == "usage":
        st = t["start_time"].to_numpy()
        keep &= (st >= a.day_lo * DAY_US) & (st < a.day_hi * DAY_US)
    t = t.filter(pa.array(keep))
    if a.table == "usage":
        au = t["average_usage"]
        out = pa.table({"start_time": t["start_time"], "collection_id": t["collection_id"],
                        "instance_index": t["instance_index"], "machine_id": t["machine_id"],
                        "cpu": pc.struct_field(au, "cpus"), "mem": pc.struct_field(au, "memory")})
    else:
        rr = t["resource_request"]
        out = pa.table({"time": t["time"], "type": t["type"], "collection_id": t["collection_id"],
                        "instance_index": t["instance_index"],
                        "req_cpu": pc.struct_field(rr, "cpus"), "req_mem": pc.struct_field(rr, "memory")})
    pq.write_table(out, dst + ".part")
    os.replace(dst + ".part", dst)
    return i, out.num_rows


if __name__ == "__main__":
    last = a.last if a.last is not None else NSHARDS[a.table] - 1
    t0, n = time.time(), 0
    with Pool(a.workers) as pool:
        for i, rows in pool.imap_unordered(one, range(a.first, last + 1)):
            n += 1
            if rows == -2:
                print("FAILED", i, flush=True)
            if n % 50 == 0:
                print(f"{n} shards, last {i} kept {rows} rows, {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)
