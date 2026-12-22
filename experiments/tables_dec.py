"""LaTeX tables for the decision-level calibration runs, from results/dec_summary.csv
(written by analyse_dec.py): means per setting and paired differences with 95% CIs and p-values,
plus the runtime table."""
import os
import sys

import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
S = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "dec_summary.csv"))
OUT = os.path.join(ROOT, "paper", "tables")
NAMES = {"google2011": "Google 2011, identical hosts, re-packing",
         "google2011-incr-hetero": "Google 2011, mixed hosts, incremental",
         "google2019": "Google 2019, identical hosts, re-packing",
         "google2019-incr-hetero": "Google 2019, mixed hosts, incremental",
         "alibaba": "Alibaba 2018, re-packing",
         "alibaba-incr": "Alibaba 2018, incremental"}
POLS = ["VM-CP", "JHC", "Controller", "JHC-D"]
LAB = {"VM-CP": "VM-CP", "JHC": "JHC", "Controller": "Feedback controller", "JHC-D": "JHC-D (ours)"}
ALPHAS = [0.01, 0.05, 0.1]


def f(x, d=2):
    return "--" if pd.isna(x) else f"{x:.{d}f}"


def means():
    L = [r"\begin{table*}[t]", r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
         r"\caption{Decision-level calibration. Realised host overflow (Ovfl.) and hosts or capacity saved "
         r"relative to request-based packing, in \%, means over five seeds and 72 test epochs, HGB-Q forecasts. "
         r"Overflow above the target $\alpha$ by more than its 95\% confidence interval is in italics.}",
         r"\label{tab:dec}", r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r" & \multicolumn{2}{c}{$\alpha=0.01$} & \multicolumn{2}{c}{$\alpha=0.05$} & \multicolumn{2}{c}{$\alpha=0.1$}\\",
         r"Policy & Ovfl.\,\% & Saved\,\% & Ovfl.\,\% & Saved\,\% & Ovfl.\,\% & Saved\,\%\\\midrule"]
    first = True
    for s, nm in NAMES.items():
        g = S[S.setting == s]
        if g.empty:
            continue
        if not first:
            L.append(r"\midrule")
        first = False
        L.append(r"\multicolumn{7}{l}{\textbf{" + nm + "}}\\\\")
        for p in POLS:
            cells = []
            for a in ALPHAS:
                r = g[(g.policy == p) & (g.alpha == a)]
                if r.empty:
                    cells += ["--", "--"]
                    continue
                r = r.iloc[0]
                o = f(100 * r.overflow)
                if r.overflow_lo > a:
                    o = r"\textit{" + o + "}"
                cells += [o, f(100 * r.saved, 1)]
            L.append(LAB[p] + " & " + " & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(os.path.join(OUT, "dec.tex"), "w").write("\n".join(L) + "\n")


def paired():
    L = [r"\begin{table*}[t]", r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
         r"\caption{Paired differences in hosts or capacity saved (percentage points) between JHC-D and "
         r"each comparator, with 95\% block-bootstrap confidence intervals over (seed, test day) blocks; "
         r"$^{*}$: two-sided Wilcoxon signed-rank $p<0.05$ over the 15 blocks.}",
         r"\label{tab:paired}", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrr}", r"\toprule",
         r"JHC-D compared with & $\alpha=0.01$ & $\alpha=0.05$ & $\alpha=0.1$\\\midrule"]
    for s, nm in NAMES.items():
        g = S[S.setting == s]
        if g.empty:
            continue
        L.append(r"\multicolumn{4}{l}{\textbf{" + nm + "}}\\\\")
        for comp in ["JHC", "Controller"]:
            cells = []
            for a in ALPHAS:
                r = g[(g.policy == f"JHC-D - {comp}") & (g.alpha == a)]
                if r.empty:
                    cells.append("--")
                    continue
                r = r.iloc[0]
                star = "$^{*}$" if r.saved_p < 0.05 else ""
                c = f"{100 * r.saved:+.1f} [{100 * r.saved_lo:+.1f}, {100 * r.saved_hi:+.1f}]{star}"
                cells.append(c.replace("-", "$-$"))
            L.append(f"\\quad vs {LAB[comp].lower() if comp == 'Controller' else comp} & " + " & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(os.path.join(OUT, "dec_paired.tex"), "w").write("\n".join(L) + "\n")


def runtime():
    L = [r"\begin{table}[t]", r"\centering\footnotesize",
         r"\caption{Run time on one CPU core (Python): calibration once before deployment, and placement per "
         r"hourly epoch, means over seeds and $\alpha$. VMs: mean number placed per epoch.}",
         r"\label{tab:runtime}", r"\begin{tabular}{lrrrr}", r"\toprule",
         r"Setting & VMs & \multicolumn{2}{c}{Calibration (s)} & Placement (ms)\\",
         r" & & JHC & JHC-D & per epoch\\\midrule"]
    for s, nm in NAMES.items():
        g = S[(S.setting == s) & S.policy.isin(["JHC", "JHC-D"])]
        if g.empty:
            continue
        c = g.groupby("policy").calib_s.mean()
        d = g[g.policy == "JHC-D"].decision_s.mean()
        L.append(f"{nm} & {g.n_vm.mean():,.0f} & {c.get('JHC', float('nan')):.1f} & "
                 f"{c.get('JHC-D', float('nan')):.1f} & {1000 * d:.0f}\\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(OUT, "runtime.tex"), "w").write("\n".join(L).replace(",", "{,}") + "\n")


if __name__ == "__main__":
    means()
    paired()
    runtime()
    print("tables written")
