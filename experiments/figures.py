"""Paper figures from results/<dataset>/epochs_s*.csv.

    python experiments/figures.py results figures

Figure 1 (tradeoff.png): realised host overflow rate against hosts saved, per
policy, at each target alpha, for both traces (mean over seeds, 95% CI bars).
"""
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)

SHOW = {  # policy -> (label, colour, marker)
    "jhc:hgb-q": ("JHC (proposed)", "#C0392B", "o"),
    "host-cp-sep:hgb-q": ("Host-level, per resource", "#7F7F7F", "s"),
    "vm-cp:hgb-q": ("Per-VM conformal", "#1F77B4", "^"),
    "gauss-cc:mq-mlp": ("Gaussian chance constr.", "#2CA02C", "D"),
    "jhc-randcal:hgb-q": ("JHC, random-group calib.", "#9467BD", "v"),
    "ctrl:hgb-q": ("Feedback controller", "#E69F00", "P"),
}
TRACES = [("google2011", "Google 2011"), ("google2019", "Google 2019"), ("alibaba", "Alibaba 2018")]


def load(ds):
    ep = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{RES}/{ds}/epochs*.csv"))])
    req = ep[ep.policy == "request"][["seed", "epoch", "hosts"]].rename(columns={"hosts": "hreq"})
    ep = ep.merge(req, on=["seed", "epoch"])
    ep["saving"] = 1 - ep.hosts / ep.hreq
    return ep


def summary(ep, pol, a):
    g = ep[(ep.policy == pol) & (ep.alpha == a)].groupby("seed")[["overflow", "saving"]].mean()
    n = len(g)
    ci = 1.96 * g.std(ddof=1) / np.sqrt(n) if n > 1 else g.mean() * 0
    return g.mean(), ci, n


def main(draw=True):
    data = {ds: load(ds) for ds, _ in TRACES}
    alphas = sorted(data["alibaba"].alpha.unique())
    rows = []
    for ds, ep in data.items():
        for a in alphas:
            for pol in SHOW:
                m, ci, n = summary(ep, pol, a)
                rows.append(dict(trace=ds, alpha=a, policy=pol, overflow=m.overflow, overflow_ci=ci.overflow,
                                 saving=m.saving, saving_ci=ci.saving, seeds=n))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "tradeoff_points.csv"), index=False)
    print(T.round(4).to_string())
    if draw:
        draw_main(T, alphas)
    return T, alphas


MAIN = ["jhc:hgb-q", "host-cp-sep:hgb-q", "ctrl:hgb-q", "vm-cp:hgb-q", "gauss-cc:mq-mlp"]


def draw_main(T, alphas, path=None):
    """Fig. 1: overflow vs target (top) and hosts saved (bottom), per trace."""
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
    fig, axes = plt.subplots(2, len(TRACES), figsize=(7.2, 4.8), sharex=True)
    xs = np.arange(len(alphas))
    off = np.linspace(-0.24, 0.24, len(MAIN))
    for j, (ds, name) in enumerate(TRACES):
        top, bot = axes[0, j], axes[1, j]
        top.plot(xs, alphas, color="#9A9A9A", lw=1, ls="--", zorder=1, label="target α")
        for k, pol in enumerate(MAIN):
            lab, col, mk = SHOW[pol]
            d = T[(T.trace == ds) & (T.policy == pol)].sort_values("alpha")
            top.errorbar(xs + off[k], d.overflow.clip(lower=1e-4), yerr=d.overflow_ci, color=col,
                         marker=mk, ms=4, lw=0, elinewidth=1, label=lab)
            bot.errorbar(xs + off[k], 100 * d.saving, yerr=100 * d.saving_ci, color=col, marker=mk,
                         ms=4, lw=0, elinewidth=1)
        top.set_yscale("log")
        top.set_yticks([0.001, 0.003, 0.01, 0.03, 0.1, 0.3])
        top.set_yticklabels(["0.1%", "0.3%", "1%", "3%", "10%", "30%"])
        top.minorticks_off()
        top.set_title(name, loc="left")
        bot.set_xticks(xs)
        bot.set_xticklabels([f"{a:g}" for a in alphas])
        bot.set_xlabel("target overflow rate α")
        for ax in (top, bot):
            ax.margins(x=0.08)
    axes[0, 0].set_ylabel("realised host-hour\noverflow (log)")
    axes[1, 0].set_ylabel("hosts saved vs\nrequest packing (%)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    path = path or os.path.join(OUT, "fig_overflow_savings.png")
    fig.savefig(path)
    return fig


if __name__ == "__main__":
    main()
    plt.close("all")
