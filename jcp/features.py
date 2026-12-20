"""Turn per-VM series into hourly decision epochs.

At an epoch starting at step s, a VM contributes
  x: its last L steps of CPU and memory, as a fraction of its request, plus time of day
  peak: its peak usage of each resource over the next H steps (absolute units)
  future: its usage at each of the next H steps (absolute units), for host overflow checks
A VM is used at an epoch only if it has no missing value in [s-L, s+H).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Epoch:
    start: int            # step index into Y
    idx: np.ndarray       # VM indices used at this epoch
    x: np.ndarray         # [n, F] model features
    hist_peak: np.ndarray # [n, 2] peak of last H steps (absolute)
    hist_max: np.ndarray  # [n, 2] max of last L steps (absolute)
    peak: np.ndarray      # [n, 2] realised peak over next H steps (absolute)
    future: np.ndarray    # [n, H, 2] realised usage over next H steps (absolute)


def make_epochs(Y: np.ndarray, req: np.ndarray, t0_step: int, L: int = 72, H: int = 12,
                step_s: int = 300, starts=None):
    N, T, _ = Y.shape
    if starts is None:
        starts = range(L, T - H + 1, H)
    frac = Y / req[:, None, :]
    out = []
    for s in starts:
        win = Y[:, s - L:s + H, :]
        ok = ~np.isnan(win).any(axis=(1, 2))
        idx = np.flatnonzero(ok)
        if idx.size == 0:
            continue
        hist = frac[idx, s - L:s, :]                       # [n, L, 2]
        sec = (t0_step + s) * step_s
        tod = 2 * np.pi * (sec % 86400) / 86400
        x = np.concatenate([
            hist.reshape(idx.size, -1),
            hist.max(axis=1), hist.mean(axis=1), hist.std(axis=1),
            hist[:, -H:, :].max(axis=1),
            np.log1p(req[idx]),
            np.tile([np.sin(tod), np.cos(tod)], (idx.size, 1)),
        ], axis=1).astype("float32")
        fut = Y[idx, s:s + H, :]
        out.append(Epoch(s, idx, x,
                         Y[idx, s - H:s, :].max(axis=1),
                         Y[idx, s - L:s, :].max(axis=1),
                         fut.max(axis=1), fut))
    return out
