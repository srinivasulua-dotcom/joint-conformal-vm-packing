"""Build data/google_5min.npz from the sampled Google 2019 cell-a usage parts.

Uses an 8-day window (days 1-9 of the trace, skipping day 0) so the split matches
the Alibaba experiment (4 train / 1 calibration / 3 test days). Google instances
are short-lived, so instances enter and leave: an instance is kept if it has at
least one day of 5-minute data in the window, and each hourly epoch packs the
instances active then. Requests come from instance_events (largest request seen).
Units: Google's normalised CPU and memory; host capacity is the trace's most
common machine shape.

    python experiments/prepare_google2019.py --parts data/raw/google_a_parts --out data/google_5min.npz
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
ap.add_argument("--min_steps", type=int, default=288)
a = ap.parse_args()

STEP_US = 300_000_000
s0 = a.start_day * 288
s1 = s0 + a.days * 288
dfs = []
for f in sorted(glob.glob(f"{a.parts}/*.parquet")):
    d = pq.read_table(f).to_pandas()
    d["step"] = (d.start_time // STEP_US).astype("int64")
    d = d[(d.step >= s0) & (d.step < s1)]
    dfs.append(d[["collection_id", "instance_index", "step", "cpu", "mem"]])
d = pd.concat(dfs)
d["key"] = d.collection_id.astype(str) + "/" + d.instance_index.astype(str)
g = d.groupby(["key", "step"])[["cpu", "mem"]].mean()
cov = g.groupby(level=0).size()
keys = cov.index[cov >= a.min_steps]
g = g.loc[keys]
cpu = g.cpu.unstack().reindex(columns=range(s0, s1))
mem = g.mem.unstack().reindex(columns=range(s0, s1))
Y = np.stack([cpu.to_numpy(), mem.to_numpy()], -1).astype("float32")
for r in range(2):
    Y[:, :, r] = pd.DataFrame(Y[:, :, r]).T.ffill(limit=3).T.to_numpy()
ev = pd.concat([pq.read_table(f).to_pandas() for f in sorted(glob.glob(f"{a.events}/*.parquet"))])
ev["key"] = ev.collection_id.astype(str) + "/" + ev.instance_index.astype(str)
rq = ev.groupby("key")[["req_cpu", "req_mem"]].max().reindex(keys)
req = rq.to_numpy()
ok = np.all(np.nan_to_num(req) > 1e-6, axis=1)
Y, req, keys = Y[ok], req[ok], np.asarray(keys)[ok]
np.savez_compressed(a.out, Y=Y, req=req.astype("float32"), t0=s0, ids=keys, cap=np.array([0.591797, 0.333496]))
print(f"{len(keys)} instances, {Y.shape[1]} steps, missing {np.isnan(Y).mean():.4f}")
