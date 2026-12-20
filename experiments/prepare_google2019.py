"""Build data/google_5min.npz from the sampled Google 2019 cell-a usage parts.

Uses an 8-day window (days 1-9 of the trace, skipping day 0) so the split matches
the other traces (4 train / 1 calibration / 3 test days). The parts must come from
all 12,085 usage shards (fetch_google2019.py), because every shard covers the whole
month. An instance is kept if it has at least --min_steps five-minute records in the
window (default 90% of the window, as for the other traces). Requests come from instance_events (largest request seen).
Units: Google's normalised CPU and memory; host capacity is the trace's most
common machine shape.

    python experiments/prepare_google2019.py --parts data/raw/google_a_full --events data/raw/google_a_events --out data/google2019_5min.npz
"""
import argparse
import glob

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("--parts", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--start_day", type=int, default=1)
ap.add_argument("--days", type=int, default=8)
ap.add_argument("--train_days", type=int, default=4)
ap.add_argument("--events", required=True)
ap.add_argument("--min_steps", type=int, default=2074)
ap.add_argument("--cap", type=float, nargs=2, default=[0.591797, 0.333496],
                help="reference host shape (the cell's most common machine)")
a = ap.parse_args()

STEP_US = 300_000_000
s0 = a.start_day * 288
s1 = s0 + a.days * 288
files = sorted(glob.glob(f"{a.parts}/*.parquet"))


def keyof(t):
    return t["collection_id"].to_numpy().astype(np.int64) * 100_000 + t["instance_index"].to_numpy().astype(np.int64)


# pass 1: five-minute records per instance (memory-light: integer keys only)
cnt = {}
for f in files:
    t = pq.read_table(f, columns=["start_time", "collection_id", "instance_index"])
    st = t["start_time"].to_numpy() // STEP_US
    k = keyof(t)[(st >= s0) & (st < s1)]
    u, c = np.unique(k, return_counts=True)
    for kk, cc in zip(u.tolist(), c.tolist()):
        cnt[kk] = cnt.get(kk, 0) + cc
keys = np.array(sorted(kk for kk, cc in cnt.items() if cc >= a.min_steps), dtype=np.int64)
print(f"{len(cnt)} instances in window, {len(keys)} with >= {a.min_steps} records", flush=True)
# pass 2: usage of the kept instances
pos = {kk: i for i, kk in enumerate(keys.tolist())}
S = np.zeros((len(keys), s1 - s0, 2), np.float64)
N = np.zeros((len(keys), s1 - s0), np.int32)
for f in files:
    t = pq.read_table(f, columns=["start_time", "collection_id", "instance_index", "cpu", "mem"])
    st = t["start_time"].to_numpy() // STEP_US
    k = keyof(t)
    m = (st >= s0) & (st < s1) & np.isin(k, keys)
    if not m.any():
        continue
    rows = np.array([pos[x] for x in k[m].tolist()])
    cols = st[m] - s0
    v = np.stack([t["cpu"].to_numpy(zero_copy_only=False)[m], t["mem"].to_numpy(zero_copy_only=False)[m]], 1)
    v = np.nan_to_num(v.astype(np.float64))
    np.add.at(S, (rows, cols), v)
    np.add.at(N, (rows, cols), 1)
with np.errstate(invalid="ignore"):
    Y = (S / N[..., None]).astype("float32")
for r in range(2):
    Y[:, :, r] = pd.DataFrame(Y[:, :, r]).T.ffill(limit=3).T.to_numpy()
ev = pd.concat([pq.read_table(f).to_pandas() for f in sorted(glob.glob(f"{a.events}/*.parquet"))])
ev["key"] = ev.collection_id.astype(np.int64) * 100_000 + ev.instance_index.astype(np.int64)
ev = ev[ev.key.isin(keys)]
rq = ev.groupby("key")[["req_cpu", "req_mem"]].max().reindex(keys)
req = rq.to_numpy()
ok = np.all(np.nan_to_num(req) > 1e-6, axis=1)
Y, req, keys = Y[ok], req[ok], keys[ok]
np.savez_compressed(a.out, Y=Y, req=req.astype("float32"), t0=s0, ids=keys, cap=np.array(a.cap))
print(f"{len(keys)} instances with requests, {Y.shape[1]} steps, missing {np.isnan(Y).mean():.4f}")
