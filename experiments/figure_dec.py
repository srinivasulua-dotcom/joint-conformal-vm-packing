"""Figure: hosts saved against realised host overflow for JHC, the feedback controller and JHC-D
in the six settings, from results/dec_summary.csv (analyse_dec.py).
Usage: python experiments/figure_dec.py [summary.csv] [out.png]"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
S = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results" / "dec_summary.csv")
OUT = sys.argv[2] if len(sys.argv) > 2 else ROOT / "paper" / "figs" / "fig_dec_frontier.png"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "axes.titlelocation": "left"})
SETT = [("google2011", "Google 2011"), ("google2019", "Google 2019"), ("alibaba", "Alibaba 2018"),
        ("google2011-incr-hetero", "Google 2011"), ("google2019-incr-hetero", "Google 2019"),
        ("alibaba-incr", "Alibaba 2018")]
POLS = [("JHC", "JHC", "#8c8c8c", "s", "--"), ("Controller", "Feedback controller", "#5b8db8", "^", ":"),
        ("JHC-D", "JHC-D (ours)", "#c2410c", "o", "-")]
fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.8))
for i, (s, nm) in enumerate(SETT):
    ax = axs.flat[i]
    for a in (1, 5, 10):
        ax.axvline(a, color="#d0d0d0", lw=0.8, zorder=0)
    for p, lab, c, mk, ls in POLS:
        g = S[(S.setting == s) & (S.policy == p)].sort_values("alpha")
        x, y = 100 * g.overflow.values, 100 * g.saved.values
        ax.errorbar(x, y, xerr=[x - 100 * g.overflow_lo, 100 * g.overflow_hi - x],
                    yerr=[y - 100 * g.saved_lo, 100 * g.saved_hi - y], color=c, marker=mk, ls=ls,
                    ms=5 if p == "JHC-D" else 4, lw=1.6 if p == "JHC-D" else 1.0, capsize=0,
                    elinewidth=0.7, label=lab)
    ax.set_xscale("log")
    ax.set_xlim(0.08, 16)
    ax.set_xticks([0.1, 1, 5, 10])
    ax.set_xticklabels(["0.1", "1", "5", "10"])
    ax.minorticks_off()
    ax.margins(y=0.08)
    ax.set_title(nm + (", re-packing" if i < 3 else ", incremental"))
    if i % 3 == 0:
        ax.set_ylabel("Hosts saved (%)")
    if i >= 3:
        ax.set_xlabel("Host overflow (%, log)")
    ax.text(-0.18, 1.02, "abcdef"[i], transform=ax.transAxes, fontweight="bold", fontsize=10)
h, lab = axs.flat[0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=2.4)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(OUT)
print("wrote", OUT)
