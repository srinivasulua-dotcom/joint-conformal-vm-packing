"""Add a heterogeneous host fleet (shapes and shares) to a prepared trace .npz.

Google 2011: machine_events CSV (time, machine_id, event_type, platform, cpu, mem).
Google 2019: machine_events parquet with a `capacity` struct (cpus, memory).
Shapes are each machine's first recorded capacity.
Shapes are the machines' capacities at their first ADD event; shapes covering less than
`min_share` of machines are dropped and the rest renormalised.

    python experiments/add_fleet.py --npz data/google2011_5min.npz --events data/google2011/machine_events/me.csv.gz
"""
import argparse

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--npz", required=True)
ap.add_argument("--events", required=True)
ap.add_argument("--min_share", type=float, default=0.01)
a = ap.parse_args()

if a.events.endswith(".csv.gz"):
    me = pd.read_csv(a.events, header=None, names=["time", "machine", "type", "platform", "cpu", "mem"])
else:
    me = pd.read_parquet(a.events)
    me = pd.DataFrame({"time": me["time"], "machine": me["machine_id"], "type": me["type"],
                       "cpu": me["capacity"].map(lambda c: c["cpus"] if c is not None else np.nan),
                       "mem": me["capacity"].map(lambda c: c["memory"] if c is not None else np.nan)})
    me["type"] = 0  # 2019 codes differ (ADD=1, UPDATE=3); use each machine's first recorded capacity
me = me[(me.type == 0) & me.cpu.notna() & me.mem.notna()].sort_values("time").drop_duplicates("machine")
shapes = me.groupby(["cpu", "mem"]).size().sort_values(ascending=False)
shapes = shapes[shapes / shapes.sum() >= a.min_share]
print((shapes / shapes.sum()).round(3).to_string())
d = dict(np.load(a.npz, allow_pickle=True))
d["fleet_shapes"] = np.array(shapes.index.tolist(), dtype=float)
d["fleet_shares"] = (shapes / shapes.sum()).to_numpy()
np.savez_compressed(a.npz, **d)
print("wrote", a.npz)
