"""Sensitivity table for JHC, JHC-D and the feedback controller (results/dec_sens), Google 2011,
mixed hosts, incremental placement, alpha = 0.05, seeds 0-2. The default row comes from
results/dec/google2011-incr-hetero with the same seeds. Writes paper/tables/dec_sens.tex."""
import glob
import os

import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
R = os.path.join(ROOT, "results")
VAR = [("default", "Default"),
       ("budget0.005", "Migration budget 0.5\\%"), ("budget0.01", "Migration budget 1\\%"),
       ("budget0.05", "Migration budget 5\\%"), ("eta0.02", "Controller gain $\\eta=0.02$"),
       ("eta0.1", "Controller gain $\\eta=0.1$"), ("eta0.2", "Controller gain $\\eta=0.2$"),
       ("gamma0.001", "ACI step $\\gamma=0.001$"), ("gamma0.02", "ACI step $\\gamma=0.02$"),
       ("cal12", "Calibration on last 12 epochs"), ("cal6", "Calibration on last 6 epochs")]
POL = {"jhc:hgb-q": "JHC", "jhc-dec:hgb-q": "JHC-D", "ctrl:hgb-q": "Ctrl"}


def load(d, seeds=(0, 1, 2)):
    fs = [f for f in glob.glob(f"{d}/epochs_s*.csv") if int(f.split("_s")[-1][:-4]) in seeds]
    df = pd.concat([pd.read_csv(f) for f in fs])
    return df[df.alpha == 0.05]


req = pd.concat([pd.read_csv(f"{R}/google2011-incr-hetero/epochs_s{s}.csv") for s in (0, 1, 2)])
req = req[req.policy == "request"][["seed", "epoch", "cap_units"]].rename(columns={"cap_units": "req"})
rows = []
for v, lab in VAR:
    d = f"{R}/dec/google2011-incr-hetero" if v == "default" else f"{R}/dec_sens/{v}"
    if not glob.glob(f"{d}/epochs_s*.csv"):
        continue
    df = load(d).merge(req, on=["seed", "epoch"])
    df["saved"] = 1 - df.cap_units / df.req
    g = df.groupby("policy").agg(o=("overflow", "mean"), s=("saved", "mean"), m=("migrated", "mean"))
    r = dict(variant=v, label=lab)
    for p, n in POL.items():
        r[n + "_o"], r[n + "_s"] = 100 * g.loc[p, "o"], 100 * g.loc[p, "s"]
    r["mig"] = 100 * g.m.mean()
    rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(f"{R}/dec_sens_summary.csv", index=False)
print(T.round(2).to_string(index=False))
L = [r"\begin{table}[t]", r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
     r"\caption{Sensitivity on Google 2011 with mixed hosts and incremental placement, $\alpha=0.05$: host "
     r"overflow and capacity saved (\%), means over seeds 0--2 and 72 test epochs. Default: migration budget 2\%, $\eta=0.05$, $\gamma=0.005$, 24 calibration epochs. One setting is changed at a "
     r"time; JHC-D has no online step, so $\eta$ and $\gamma$ affect only the controller and JHC.}",
     r"\label{tab:sens}", r"\begin{tabular}{lrrrrrr}", r"\toprule",
     r" & \multicolumn{2}{c}{JHC} & \multicolumn{2}{c}{Controller} & \multicolumn{2}{c}{JHC-D}\\",
     r"Setting & Ovfl. & Saved & Ovfl. & Saved & Ovfl. & Saved\\\midrule"]
for _, r in T.iterrows():
    L.append(r.label + " & " + " & ".join(f"{r[k]:.{2 if k.endswith('_o') else 1}f}"
                                          for k in ["JHC_o", "JHC_s", "Ctrl_o", "Ctrl_s", "JHC-D_o", "JHC-D_s"]) + r"\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(ROOT, "paper", "tables", "dec_sens.tex"), "w").write("\n".join(L) + "\n")
