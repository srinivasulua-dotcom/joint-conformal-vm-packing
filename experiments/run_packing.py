"""Main experiment: forecast-driven VM packing with host-level risk control.

Usage:
    python experiments/run_packing.py --data data/alibaba_5min.npz --out results/alibaba --seeds 0 1 2 3 4

Split (by time, no leakage): first `train_days` days fit the forecasters, the next
`cal_days` calibrate, the rest is the test period. All decisions are hourly.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from jcp.features import make_epochs  # noqa: E402
from jcp.forecasters import HGBQuantile, LastPeak, MQMLP, RidgePeak  # noqa: E402
import jcp.packing as jp  # noqa: E402
from jcp.packing import (Policy, calibrate_decision, calibrate_host, calibrate_vm_cp,  # noqa: E402
                         conformal_q, ffd, host_outcomes, joint_scores)

Z90 = 1.2815515655446004


def predict_all(model, epochs, req, homo=False):
    out = []
    for e in epochs:
        m, u, s = model.predict(e, req)
        m = np.maximum(m, 0)
        u = np.maximum(u, m)
        sigma = s if homo else s / Z90           # Gaussian scale for chance constraints
        if homo:
            s = s * Z90                          # comparable spread for host scores
        out.append(dict(m=m, u=u, s=np.maximum(s, 1e-6), sigma=np.maximum(sigma, 1e-6),
                        peak=e.peak, future=e.future, req=req[e.idx], ids=e.idx))
    return out


def run_policy(name, kind, preds_cal, preds_test, alpha, aci=False, packing_aware=True, gamma=0.005,
               window=2000, mode="fresh", eta=0.05):
    t_cal = time.perf_counter()
    dec_info = {}
    if kind == "jhc-dec":
        # decision-level calibration: start from JHC's standardisation, then calibrate the multiplier
        # on the realised overflow of hosts placed by the test-time procedure
        _, _, lam0 = calibrate_host(preds_cal, "jhc", alpha, packing_aware=True, mode=mode)
        kdec, tdec, rdec = calibrate_decision(preds_cal, alpha, lam0, mode=mode)
        dec_info = dict(t_dec=float(tdec), cal_overflow=float(rdec) if rdec is not None else np.nan)
        kind = "jhc-fixed"
    pol = Policy(kind, alpha)
    if kind == "jhc-fixed":
        pol.kvec = kdec
    inc = jp.Incremental() if mode == "incremental" else None
    vm_q = None
    buf = None
    if kind == "vm-cp":
        vm_q = calibrate_vm_cp(preds_cal, alpha)
    if kind in ("host-cp-sep", "jhc", "jhc-shared"):
        pol.kvec, buf, lam = calibrate_host(preds_cal, kind, alpha, packing_aware=packing_aware, mode=mode)
    if kind == "ctrl":
        # Online feedback controller (no conformal calibration): one margin multiplier for both
        # resources, updated multiplicatively from the realised host overflow fraction so that the
        # long-run rate tracks alpha. Warm-started by running it over the calibration epochs.
        pol.kvec = np.full(2, 1.0)
        warm = jp.Incremental() if mode == "incremental" else None
        for p in preds_cal:
            if warm is None:
                a_, nh_, hm_, hv_, caps_ = ffd(p["m"], p["s"] ** 2, pol.kvec)
            else:
                a_, nh_, hm_, hv_, caps_, _ = warm.step(p["ids"], p["m"], p["s"] ** 2, pol.kvec)
            _, ov_, _, _, _ = host_outcomes(a_, nh_, p["future"], hm_, hv_, caps_)
            pol.kvec = np.clip(pol.kvec * np.exp(eta * (ov_.any(axis=1).mean() - alpha) / alpha), 0.0, 50.0)
    a_t = alpha
    rows = []
    cal_s = time.perf_counter() - t_cal
    for t, p in enumerate(preds_test):
        t_dec = time.perf_counter()
        if kind in ("jhc", "jhc-shared") and aci:
            pol.kvec = lam[0] + conformal_q(buf[-window:], float(np.clip(a_t, 1e-3, 0.5))) * lam[1]
        cm, cv = pol.loads(p["m"], p["u"], p["s"], p["sigma"], p["req"], vm_q)
        migrated = 0
        if inc is None:
            assign, nh, hm, hv, caps = ffd(cm, cv, pol.k())
        else:
            assign, nh, hm, hv, caps, migrated = inc.step(p["ids"], cm, cv, pol.k())
        dec_s = time.perf_counter() - t_dec
        # host scores always use the forecaster's own m and s so ACI sees comparable scores
        hm_s = np.zeros((nh, 2)); hv_s = np.zeros((nh, 2))
        np.add.at(hm_s, assign, p["m"]); np.add.at(hv_s, assign, p["s"] ** 2)
        A, over, sr, sj, util = host_outcomes(assign, nh, p["future"], hm_s, hv_s, caps)
        err = over.any(axis=1).mean()
        if kind == "ctrl":
            pol.kvec = np.clip(pol.kvec * np.exp(eta * (err - alpha) / alpha), 0.0, 50.0)
        if kind in ("jhc", "jhc-shared") and aci:
            buf = np.concatenate([buf, joint_scores(sr, lam)])
            a_t = a_t + gamma * (alpha - err)
        rows.append(dict(policy=name, alpha=alpha, epoch=t, n_vm=len(cm), hosts=nh,
                         cap_units=float((caps / jp.CAP).mean(axis=1).sum()), migrated=migrated / len(cm),
                         overflow=err, over_cpu=over[:, 0].mean(), over_mem=over[:, 1].mean(),
                         util_cpu=util[:, 0].mean(), util_mem=util[:, 1].mean(),
                         k=float(np.max(pol.k())) if np.isfinite(np.max(pol.k())) else np.nan,
                         decision_s=dec_s, calib_s=cal_s, **dec_info))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.01, 0.05, 0.1])
    ap.add_argument("--train_days", type=float, default=4)
    ap.add_argument("--cal_days", type=float, default=1)
    ap.add_argument("--max_vms", type=int, default=0, help="subsample VMs (0 = all)")
    ap.add_argument("--tag", default="", help="suffix for output files (to run seeds in parallel)")
    ap.add_argument("--mode", choices=["fresh", "incremental"], default="fresh",
                    help="fresh: re-pack every epoch; incremental: keep placements, migrate only on violation")
    ap.add_argument("--hetero", action="store_true", help="heterogeneous hosts from fleet_shapes/fleet_shares in the npz")
    ap.add_argument("--configs", default="all", help="all | core (skip forecaster and ablation variants) | dec (JHC, JHC-D, controller)")
    ap.add_argument("--models", default="all", help="all | hgb-q (fit only the HGB-Q forecaster)")
    ap.add_argument("--budget", type=float, default=0.02, help="incremental placement: migration budget per epoch")
    ap.add_argument("--gamma", type=float, default=0.005, help="ACI step size")
    ap.add_argument("--eta", type=float, default=0.05, help="feedback controller gain")
    ap.add_argument("--cal_last", type=int, default=0, help="use only the last N calibration epochs (0 = all)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    d = np.load(a.data)
    Y, req, t0 = d["Y"], d["req"], int(d["t0"])
    if "cap" in d:
        jp.set_capacity(*d["cap"])
    jp.MIGRATION_BUDGET = a.budget
    if a.hetero:
        jp.set_fleet(d["fleet_shapes"], d["fleet_shares"])
        print("fleet shapes", d["fleet_shapes"].tolist(), "shares", d["fleet_shares"].round(3).tolist())
    print("host capacity", jp.CAP)
    if a.max_vms and len(Y) > a.max_vms:
        sel = np.random.default_rng(123).choice(len(Y), a.max_vms, replace=False)
        Y, req = Y[sel], req[sel]
    steps_day = 288
    epochs = make_epochs(Y, req, t0)
    tr = [e for e in epochs if e.start < a.train_days * steps_day]
    ca = [e for e in epochs if a.train_days * steps_day <= e.start < (a.train_days + a.cal_days) * steps_day]
    te = [e for e in epochs if e.start >= (a.train_days + a.cal_days) * steps_day]
    if a.cal_last:
        ca = ca[-a.cal_last:]
    info = dict(n_vms=int(len(Y)), steps=int(Y.shape[1]), epochs_train=len(tr), epochs_cal=len(ca),
                epochs_test=len(te), rows_train=int(sum(len(e.idx) for e in tr)),
                mean_vms_test=float(np.mean([len(e.idx) for e in te])))
    print(json.dumps(info))
    json.dump(info, open(os.path.join(a.out, "split.json"), "w"), indent=1)

    all_rows, acc_rows = [], []
    for seed in a.seeds:
        t = time.time()
        if a.models == "hgb-q":
            models = {"hgb-q": HGBQuantile(seed=seed).fit(tr, req)}
        else:
            models = {
                "last-peak": LastPeak().fit(tr, req),
                "ridge": RidgePeak().fit(tr, req),
                "hgb-q": HGBQuantile(seed=seed).fit(tr, req),
                "mq-mlp": MQMLP(seed=seed).fit(tr, req),
            }
        print(f"seed {seed}: models fitted in {time.time() - t:.0f}s", flush=True)
        P = {}
        for k, mdl in models.items():
            homo = k in ("last-peak", "ridge")
            P[k] = (predict_all(mdl, ca, req, homo), predict_all(mdl, te, req, homo))
            # forecast accuracy on the test period (peak, fraction of request)
            m = np.concatenate([p["m"] / p["req"] for p in P[k][1]])
            u = np.concatenate([p["u"] / p["req"] for p in P[k][1]])
            y = np.concatenate([p["peak"] / p["req"] for p in P[k][1]])
            for r, rn in enumerate(["cpu", "mem"]):
                acc_rows.append(dict(seed=seed, model=k, resource=rn,
                                     mae=float(np.abs(y[:, r] - m[:, r]).mean()),
                                     rmse=float(np.sqrt(((y[:, r] - m[:, r]) ** 2).mean())),
                                     cover90=float((y[:, r] <= u[:, r]).mean()) if k in ("hgb-q", "mq-mlp") else np.nan))
        configs = [
            ("request", "request", "mq-mlp", {}),
            ("point:last-peak", "point", "last-peak", {}),
            ("point:mq-mlp", "point", "mq-mlp", {}),
            ("vm-cp:mq-mlp", "vm-cp", "mq-mlp", {}),
            ("gauss-cc:ridge", "gauss-cc", "ridge", {}),
            ("gauss-cc:mq-mlp", "gauss-cc", "mq-mlp", {}),
            ("host-cp-sep:mq-mlp", "host-cp-sep", "mq-mlp", {}),
            ("host-cp-sep:hgb-q", "host-cp-sep", "hgb-q", {}),
            ("vm-cp:hgb-q", "vm-cp", "hgb-q", {}),
            ("jhc:mq-mlp", "jhc", "mq-mlp", dict(aci=True)),
            ("jhc:hgb-q", "jhc", "hgb-q", dict(aci=True)),
            ("jhc:ridge", "jhc", "ridge", dict(aci=True)),
            ("jhc-noaci:hgb-q", "jhc", "hgb-q", {}),
            ("jhc-randcal:hgb-q", "jhc", "hgb-q", dict(packing_aware=False, aci=True)),
            ("jhc-shared:hgb-q", "jhc-shared", "hgb-q", dict(aci=True)),
            ("ctrl:hgb-q", "ctrl", "hgb-q", {}),
        ]
        if a.configs == "core":
            keep = {"request", "point:last-peak", "gauss-cc:ridge", "gauss-cc:mq-mlp", "vm-cp:hgb-q",
                    "host-cp-sep:hgb-q", "jhc:hgb-q", "jhc-noaci:hgb-q", "ctrl:hgb-q"}
            configs = [c for c in configs if c[0] in keep]
        if a.configs == "dec":
            configs = [("jhc:hgb-q", "jhc", "hgb-q", dict(aci=True)),
                       ("jhc-dec:hgb-q", "jhc-dec", "hgb-q", {}),
                       ("ctrl:hgb-q", "ctrl", "hgb-q", {})]
        for c in configs:
            if c[1] == "jhc" and c[3].get("aci"):
                c[3]["gamma"] = a.gamma
            if c[1] == "ctrl":
                c[3]["eta"] = a.eta
        for alpha in a.alphas:
            for name, kind, fc, kw in configs:
                if kind in ("request", "point") and alpha != a.alphas[0]:
                    continue  # these do not depend on alpha
                rows = run_policy(name, kind, P[fc][0], P[fc][1], alpha, mode=a.mode, **kw)
                for r in rows:
                    r["seed"] = seed
                all_rows += rows
        print(f"seed {seed}: done in {time.time() - t:.0f}s", flush=True)
        pd.DataFrame(all_rows).to_csv(os.path.join(a.out, f"epochs{a.tag}.csv"), index=False)
        pd.DataFrame(acc_rows).to_csv(os.path.join(a.out, f"forecast_accuracy{a.tag}.csv"), index=False)


if __name__ == "__main__":
    main()
