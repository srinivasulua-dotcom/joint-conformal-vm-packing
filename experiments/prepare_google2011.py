"""Build data/google2011_5min.npz from the sampled Google 2011 parts.

Window: days 1-9 of the trace (skipping day 0), 4 train / 1 calibration / 3 test days.
Tasks need >= 90% coverage of 5-minute windows in that window. Requests are the
largest CPU and memory request seen in task_events. Units are Google's normalised
units; host capacity is the most common machine shape of the 2011 trace (0.5 CPU, 0.4995 memory).

    python experiments/prepare_google2011.py --raw data/raw/google2011 --out data/google2011_5min.npz
"""
import argparse
import glob

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--start_day", type=int, default=1)
ap.add_argument("--days", type=int, default=8)
ap.add_argument("--min_coverage", type=float, default=0.9)
a = ap.parse_args()

OFFSET_US = 600_000_000          # the 2011 trace's timestamps start at 600 s
STEP_US = 300_000_000
s0, s1 = a.start_day * 288, (a.start_day + a.days) * 288
u = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{a.raw}/task_usage/*.parquet"))])
u["step"] = ((u.start - OFFSET_US) // STEP_US).astype("int64")
u = u[(u.step >= s0) & (u.step < s1)]
u["key"] = u.job.astype(str) + "/" + u.task.astype(str)
g = u.groupby(["key", "step"])[["cpu", "mem"]].mean()
cov = g.groupby(level=0).size() / (s1 - s0)
keys = cov.index[cov >= a.min_coverage]
g = g.loc[keys]
cpu = g.cpu.unstack().reindex(index=keys, columns=range(s0, s1))
mem = g.mem.unstack().reindex(index=keys, columns=range(s0, s1))
Y = np.stack([cpu.to_numpy(), mem.to_numpy()], -1).astype("float32")
for r in range(2):
    Y[:, :, r] = pd.DataFrame(Y[:, :, r]).T.ffill(limit=3).T.to_numpy()
e = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{a.raw}/task_events/*.parquet"))])
e["key"] = e.job.astype(str) + "/" + e.task.astype(str)
rq = e.groupby("key")[["req_cpu", "req_mem"]].max().reindex(keys).to_numpy()
ok = np.all(np.nan_to_num(rq) > 1e-6, axis=1)
Y, rq, keys = Y[ok], rq[ok].astype("float32"), np.asarray(keys)[ok]
np.savez_compressed(a.out, Y=Y, req=rq, t0=s0, ids=keys, cap=np.array([0.5, 0.4995]))
print(f"{len(keys)} tasks, {Y.shape[1]} steps, missing {np.isnan(Y).mean():.4f}")
print("usage/request median: cpu", float(np.nanmedian(Y[:, :, 0] / rq[:, None, 0])),
      "mem", float(np.nanmedian(Y[:, :, 1] / rq[:, None, 1])))
