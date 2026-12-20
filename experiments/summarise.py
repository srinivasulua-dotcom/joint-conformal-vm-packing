"""Summarise results/<dataset>/epochs.csv into the paper's tables.

    python experiments/summarise.py results/alibaba

Writes summary.csv (mean and 95% CI over seeds of per-seed averages) and
summary.md. Host savings are relative to request-based packing at the same epochs.
"""
import os
import sys

import numpy as np
import pandas as pd

d = sys.argv[1]
import glob  # noqa: E402
ep = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(d, "epochs*.csv")))])
# Savings in capacity units (equal to host counts when all hosts have the reference shape).
size = "cap_units" if "cap_units" in ep.columns else "hosts"
if "migrated" not in ep.columns:
    ep["migrated"] = 0.0
req = ep[ep.policy == "request"][["seed", "epoch", size]].rename(columns={size: "size_req"})
ep = ep.merge(req, on=["seed", "epoch"])
ep["saving"] = 1 - ep[size] / ep.size_req
alphas = sorted(ep.alpha.unique())
base = ep.policy.isin(["request"]) | ep.policy.str.startswith("point:")
rows = []
for a in alphas:
    sub = pd.concat([ep[(~base) & (ep.alpha == a)], ep[base].assign(alpha=a)])
    per_seed = sub.groupby(["policy", "seed"]).agg(
        overflow=("overflow", "mean"), over_cpu=("over_cpu", "mean"), over_mem=("over_mem", "mean"),
        saving=("saving", "mean"), util_cpu=("util_cpu", "mean"), util_mem=("util_mem", "mean"),
        migrated=("migrated", "mean"), p95_epoch_overflow=("overflow", lambda x: np.quantile(x, 0.95))).reset_index()
    for pol, g in per_seed.groupby("policy"):
        r = dict(alpha=a, policy=pol, seeds=len(g))
        for c in ["overflow", "over_cpu", "over_mem", "saving", "util_cpu", "util_mem", "migrated", "p95_epoch_overflow"]:
            m, s = g[c].mean(), g[c].std(ddof=1) if len(g) > 1 else 0.0
            r[c] = m
            r[c + "_ci"] = 1.96 * s / np.sqrt(len(g)) if len(g) > 1 else np.nan
        rows.append(r)
S = pd.DataFrame(rows)
S.to_csv(os.path.join(d, "summary.csv"), index=False)
with open(os.path.join(d, "summary.md"), "w") as f:
    for a in alphas:
        t = S[S.alpha == a].sort_values("saving", ascending=False)
        f.write(f"\n### Target overflow rate alpha = {a}\n\n")
        f.write("| Policy | Host overflow | CPU overflow | Mem overflow | Hosts saved vs request | CPU util | Mem util | Migrated/epoch |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for _, r in t.iterrows():
            f.write(f"| {r.policy} | {100*r.overflow:.2f}% ± {100*np.nan_to_num(r.overflow_ci):.2f} | "
                    f"{100*r.over_cpu:.2f}% | {100*r.over_mem:.2f}% | {100*r.saving:.1f}% ± {100*np.nan_to_num(r.saving_ci):.1f} | "
                    f"{100*r.util_cpu:.1f}% | {100*r.util_mem:.1f}% | {100*r.migrated:.2f}% |\n")
print(open(os.path.join(d, "summary.md")).read())
