"""Significance and runtime analysis of the decision-level calibration runs (results/dec).

For every setting, target alpha and policy it reports the mean host overflow rate and hosts (or
capacity) saved relative to request-based packing, with 95% block-bootstrap confidence intervals.
Blocks are (seed, test day) pairs, so hours of the same day stay together. Paired differences
(JHC-D minus JHC, JHC-D minus the controller, JHC-D minus per-VM bounds) are bootstrapped on the
same resampled blocks and tested with a two-sided Wilcoxon signed-rank test over blocks.

The request-based baseline and the per-VM conformal policy come from the main runs in
results/<setting>, which use the same seeds, VM samples and epochs.

Usage: python experiments/analyse_dec.py [--root results] [--out results/dec_summary.csv]
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

SETTINGS = ["google2011", "google2011-incr-hetero", "google2019", "google2019-incr-hetero",
            "alibaba", "alibaba-incr"]
POL = {"jhc-dec:hgb-q": "JHC-D", "jhc:hgb-q": "JHC", "ctrl:hgb-q": "Controller", "vm-cp:hgb-q": "VM-CP"}
PAIRS = [("JHC-D", "JHC"), ("JHC-D", "Controller"), ("JHC-D", "VM-CP")]
B = 5000


def load(root, setting):
    dec = [pd.read_csv(f) for f in sorted(glob.glob(f"{root}/dec/{setting}/epochs_s*.csv"))]
    if not dec:
        return None
    dec = pd.concat(dec)
    seeds = sorted(dec.seed.unique())
    main = pd.concat([pd.read_csv(f"{root}/{setting}/epochs_s{s}.csv") for s in seeds
                      if os.path.exists(f"{root}/{setting}/epochs_s{s}.csv")])
    req = main[main.policy == "request"][["seed", "epoch", "cap_units"]].rename(columns={"cap_units": "req"})
    vm = main[main.policy == "vm-cp:hgb-q"]
    df = pd.concat([dec, vm[vm.seed.isin(seeds)]], ignore_index=True)
    df = df[df.policy.isin(POL)].merge(req, on=["seed", "epoch"], how="inner")
    df["saved"] = 1 - df.cap_units / df.req
    df["pol"] = df.policy.map(POL)
    df["day"] = df.epoch // 24
    df["block"] = df.seed.astype(str) + "-" + df.day.astype(str)
    return df


def summarise(df, setting, rng):
    rows = []
    for a, g in df.groupby("alpha"):
        piv = {m: g.pivot_table(index="block", columns="pol", values=m, aggfunc="mean")
               for m in ("overflow", "saved")}
        blocks = piv["overflow"].index.values
        idx = rng.integers(0, len(blocks), size=(B, len(blocks)))
        for p in piv["overflow"].columns:
            r = dict(setting=setting, alpha=a, policy=p, n_blocks=len(blocks),
                     n_seeds=g.seed.nunique())
            for m in ("overflow", "saved"):
                v = piv[m][p].values
                bs = v[idx].mean(axis=1)
                r[m], r[m + "_lo"], r[m + "_hi"] = v.mean(), *np.percentile(bs, [2.5, 97.5])
            sub = g[g.pol == p]
            r["mig"] = sub.migrated.mean() if "migrated" in sub else np.nan
            r["decision_s"] = sub.decision_s.mean() if "decision_s" in sub else np.nan
            r["calib_s"] = sub.groupby("seed").calib_s.first().mean() if "calib_s" in sub else np.nan
            r["n_vm"] = sub.n_vm.mean()
            r["t_dec"] = sub.groupby("seed").t_dec.first().mean() if "t_dec" in sub else np.nan
            rows.append(r)
        for p1, p2 in PAIRS:
            if p1 not in piv["overflow"] or p2 not in piv["overflow"]:
                continue
            r = dict(setting=setting, alpha=a, policy=f"{p1} - {p2}", n_blocks=len(blocks),
                     n_seeds=g.seed.nunique())
            for m in ("overflow", "saved"):
                d = (piv[m][p1] - piv[m][p2]).values
                bs = d[idx].mean(axis=1)
                r[m], r[m + "_lo"], r[m + "_hi"] = d.mean(), *np.percentile(bs, [2.5, 97.5])
                r[m + "_p"] = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--out", default="results/dec_summary.csv")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    rows = []
    for s in SETTINGS:
        df = load(args.root, s)
        if df is not None:
            rows += summarise(df, s, rng)
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        cols = ["setting", "alpha", "policy", "n_seeds", "overflow", "overflow_lo", "overflow_hi",
                "saved", "saved_lo", "saved_hi", "overflow_p", "saved_p", "calib_s", "decision_s", "t_dec", "mig"]
        print(out[[c for c in cols if c in out]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
