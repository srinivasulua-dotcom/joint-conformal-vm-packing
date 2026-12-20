"""Load the Alibaba 2018 cluster trace into per-container CPU and memory series.

Input: a (sampled) container_usage CSV and container_meta.csv from
https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2018

Units (assumption, documented in the paper):
  cpu_util_percent is a percentage of the container's own cpu_request
  (cpu_request: 100 = one core); mem_util_percent is a percentage of the
  container's own mem_size (normalised so that a machine has 100).
Output arrays are in absolute units: CPU cores and normalised memory, so they
can be packed onto machines of 96 cores and 100 memory units.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

USAGE_COLS = ["cid", "mid", "ts", "cpu", "mem", "cpi", "mem_gps", "mpki",
              "net_in", "net_out", "disk"]
META_COLS = ["cid", "mid", "ts", "app", "status", "cpu_request", "cpu_limit", "mem_size"]
HOST_CPU, HOST_MEM = 96.0, 100.0


def load_meta(path: str) -> pd.DataFrame:
    m = pd.read_csv(path, header=None, names=META_COLS)
    m = m.sort_values("ts").drop_duplicates("cid", keep="last")
    m["cid"] = m.cid.str[2:].astype("int32")
    return m.set_index("cid")[["app", "cpu_request", "mem_size"]]


def load_usage(path: str, step_s: int = 300, chunksize: int = 2_000_000) -> pd.DataFrame:
    """Average raw samples into fixed steps per container (long format)."""
    parts = []
    for ch in pd.read_csv(path, header=None, names=USAGE_COLS, usecols=["cid", "ts", "cpu", "mem"],
                          chunksize=chunksize, dtype={"cid": str, "ts": "float64", "cpu": "float32", "mem": "float32"},
                          on_bad_lines="skip"):
        ch = ch.dropna(subset=["cid", "ts", "cpu", "mem"])
        ch = ch[ch.cid.str.startswith("c_")]
        ch["cid"] = ch.cid.str[2:].astype("int32")
        ch["step"] = (ch.ts // step_s).astype("int32")
        parts.append(ch.groupby(["cid", "step"])[["cpu", "mem"]].agg(["sum", "count"]))
    agg = pd.concat(parts).groupby(level=[0, 1]).sum()
    out = pd.DataFrame({
        "cpu": agg[("cpu", "sum")] / agg[("cpu", "count")],
        "mem": agg[("mem", "sum")] / agg[("mem", "count")],
    })
    return out


def load_agg(path: str, chunksize: int = 10_000_000) -> pd.DataFrame:
    """Read the output of experiments/aggregate_alibaba.sh (cid,step,cpu_sum,mem_sum,count)."""
    parts = []
    for ch in pd.read_csv(path, header=None, names=["cid", "step", "cs", "ms", "n"], chunksize=chunksize,
                          dtype={"cid": "int32", "step": "int32", "cs": "float64", "ms": "float64", "n": "int32"}):
        parts.append(ch.groupby(["cid", "step"]).sum())
        while len(parts) > 1 and sum(len(p) for p in parts) > 30_000_000:
            parts = [pd.concat(parts).groupby(level=[0, 1]).sum()]
    agg = pd.concat(parts).groupby(level=[0, 1]).sum()
    return pd.DataFrame({"cpu": (agg.cs / agg.n).astype("float32"), "mem": (agg.ms / agg.n).astype("float32")})


def to_arrays(usage: pd.DataFrame, meta: pd.DataFrame, min_coverage: float = 0.9):
    """Return ids, Y[N, T, 2] (cores, memory units) with NaN for missing steps, and requests[N, 2]."""
    cids = usage.index.get_level_values(0).unique()
    steps = usage.index.get_level_values(1)
    t0, t1 = int(steps.min()), int(steps.max())
    T = t1 - t0 + 1
    keep = [c for c in cids if c in meta.index]
    cpu = usage["cpu"].unstack(level=1).reindex(index=keep, columns=range(t0, t1 + 1))
    mem = usage["mem"].unstack(level=1).reindex(index=keep, columns=range(t0, t1 + 1))
    cov = cpu.notna().mean(axis=1)
    sel = cov.index[cov >= min_coverage]
    req = meta.loc[sel]
    cores = req.cpu_request.to_numpy()[:, None] / 100.0
    memsz = req.mem_size.to_numpy()[:, None]
    Y = np.stack([cpu.loc[sel].to_numpy() / 100.0 * cores,
                  mem.loc[sel].to_numpy() / 100.0 * memsz], axis=-1).astype("float32")
    requests = np.stack([cores[:, 0], memsz[:, 0]], axis=-1).astype("float32")
    return np.asarray(sel), Y, requests, t0
