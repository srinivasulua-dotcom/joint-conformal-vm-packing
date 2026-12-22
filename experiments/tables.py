"""LaTeX tables for the paper from results/<trace>/summary.csv.

    python experiments/tables.py results paper/tables
"""
import os
import sys

import pandas as pd

RES, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
TRACES = [("google2011", "Google 2011"), ("google2019", "Google 2019"), ("alibaba", "Alibaba 2018")]
ROBUST = [("google2011-hetero", "Google 2011, mixed host shapes"), ("google2019-hetero", "Google 2019, mixed host shapes"),
          ("google2011-incr-hetero", "Google 2011, mixed hosts, incremental"),
          ("google2019-incr-hetero", "Google 2019, mixed hosts, incremental"),
          ("alibaba-incr", "Alibaba 2018, incremental")]
MAIN = [("request", "Request (no overcommit)"), ("point:last-peak", "Point, last-hour peak"),
        ("point:mq-mlp", "Point, MQ-MLP"), ("gauss-cc:ridge", "Gauss-CC, ridge"),
        ("gauss-cc:mq-mlp", "Gauss-CC, MQ-MLP"), ("vm-cp:hgb-q", "VM-CP, HGB-Q"),
        ("vm-cp:mq-mlp", "VM-CP, MQ-MLP"), ("host-cp-sep:hgb-q", "Host-CP-sep, HGB-Q"),
        ("jhc:hgb-q", "JHC, HGB-Q"), ("jhc:mq-mlp", "JHC, MQ-MLP"), ("jhc:ridge", "JHC, ridge"),
        ("ctrl:hgb-q", "Feedback controller, HGB-Q")]
ROB_POL = [("request", "Request"), ("gauss-cc:mq-mlp", "Gauss-CC, MQ-MLP"), ("vm-cp:hgb-q", "VM-CP"),
           ("host-cp-sep:hgb-q", "Host-CP-sep"), ("jhc:hgb-q", "JHC"), ("ctrl:hgb-q", "Feedback controller")]
ABL = [("jhc:hgb-q", "JHC (full)"), ("jhc-noaci:hgb-q", "without ACI"),
       ("jhc-randcal:hgb-q", "random-group calibration"), ("jhc-shared:hgb-q", "one shared multiplier"),
       ("host-cp-sep:hgb-q", "per-resource, $\\alpha/2$ each")]


def cell(r, a, bold_ok=True):
    o, s = 100 * r.overflow, 100 * r.saving
    of = f"{o:.2f}"
    if o > 100 * a * 1.1 and r.policy != "request":
        of = f"\\textit{{{of}}}"
    return f"{of} & {s:.1f}"


def table(rows, caption, label, path, traces=TRACES):
    S = {ds: pd.read_csv(f"{RES}/{ds}/summary.csv") for ds, _ in traces}
    alphas = sorted(S[traces[0][0]].alpha.unique())
    lines = ["\\begin{table*}[p]", "\\centering\\footnotesize\\renewcommand{\\arraystretch}{0.92}\\setlength{\\tabcolsep}{4pt}", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\begin{tabular}{l" + "rr" * len(alphas) + "}", "\\toprule"]
    for ds, name in traces:
        if ds == traces[0][0]:
            lines.append(" & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{$\\alpha={a:g}$}}" for a in alphas) + "\\\\")
            lines.append("Policy" + " & Ovfl.\\,\\% & Saved\\,\\%" * len(alphas) + "\\\\\\midrule")
        lines.append(f"\\multicolumn{{{1 + 2 * len(alphas)}}}{{l}}{{\\textbf{{{name}}}}}\\\\")
        for pol, lab in rows:
            cells = []
            for a in alphas:
                r = S[ds][(S[ds].policy == pol) & (S[ds].alpha == a)]
                cells.append(cell(r.iloc[0], a) if len(r) else "-- & --")
            lines.append(lab + " & " + " & ".join(cells) + "\\\\")
        lines.append("\\midrule" if ds != traces[-1][0] else "\\bottomrule")
    lines += ["\\end{tabular}", "\\end{table*}"]
    open(path, "w").write("\n".join(lines) + "\n")


table(MAIN, "Realised host overflow rate (Ovfl., \\% of host-hours) and hosts saved relative to request-based "
      "packing (Saved, \\%), mean over five seeds and 72 test epochs. Overflow in italics exceeds the target "
      "$\\alpha$ by more than 10\\%. Policies without a risk parameter are repeated across $\\alpha$.",
      "tab:main", os.path.join(OUT, "main.tex"))
table(ABL, "Ablation of JHC (all with the HGB-Q forecaster); columns as in Table~\\ref{tab:main}.",
      "tab:ablation", os.path.join(OUT, "ablation.tex"))
table(ROB_POL, "Robustness: mixed host shapes drawn from each Google cell's machine population, and incremental "
      "placement (VMs stay on their host unless the constraint is violated; at most 2\\% of VMs migrated per epoch "
      "to drain hosts). Saved: capacity saved relative to request-based packing in the same setting. Columns as in "
      "Table~\\ref{tab:main}.", "tab:robust", os.path.join(OUT, "robust.tex"), ROBUST)
print("wrote", OUT)
