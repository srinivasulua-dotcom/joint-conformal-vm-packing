"""Forecast-driven VM packing with host-level risk control.

Every policy packs the VMs of one epoch onto identical hosts with First-Fit
Decreasing. A host accepts a VM if, for each resource r,

    sum_i m_i^r + k^r * g(host)^r  <=  C^r

where m are central forecasts and g is a policy-specific margin:

  request     m = request, k = 0                        (no overcommit)
  point       m = point forecast, k = 0                 (overcommit, no margin)
  vm-cp       m = per-VM conformal upper bound, k = 0   (per-VM calibration, then summed)
  gauss-cc    g = sqrt(sum sigma_i^2), k = z_{1-alpha/2} (chance constraint, Bonferroni over resources)
  host-cp-sep g = sqrt(sum s_i^2), k^r = conformal quantile of host score for resource r at 1-alpha/2
  jhc         g = sqrt(sum s_i^2), k = conformal quantile of the JOINT host score
              max_r (A^r - sum m^r) / sqrt(sum s^2),  A^r = realised aggregate peak

For jhc, if a host's joint score is <= k the host cannot overflow in any
resource, so P(overflow) <= P(score > k), which split conformal bounds by alpha
for exchangeable hosts. Packing-aware calibration computes the scores on hosts
that the policy itself packed, and adaptive conformal inference (ACI) adjusts
the level online under drift.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

CAP = np.array([96.0, 100.0])  # host capacity (cores, memory units); set per dataset


def set_capacity(cpu, mem):
    global CAP
    CAP = np.array([float(cpu), float(mem)])


def ffd(size_m, size_v, k, cap=None):
    """First-Fit Decreasing. size_m [n,2] central loads, size_v [n,2] variance-like terms, k [2]."""
    cap = CAP if cap is None else cap
    n = len(size_m)
    order = np.argsort(-(size_m / cap).max(axis=1))
    hm = np.zeros((n, 2))
    hv = np.zeros((n, 2))
    assign = np.empty(n, dtype=np.int64)
    nh = 0
    for i in order:
        if nh:
            fm = hm[:nh] + size_m[i]
            fv = hv[:nh] + size_v[i]
            ok = np.all(fm + k * np.sqrt(fv) <= cap, axis=1)
            j = int(np.argmax(ok)) if ok.any() else -1
        else:
            j = -1
        if j < 0:
            j = nh
            nh += 1
        hm[j] += size_m[i]
        hv[j] += size_v[i]
        assign[i] = j
    return assign, nh, hm[:nh], hv[:nh]


def host_outcomes(assign, nh, future, hm, hv):
    """Realised aggregate peak per host and resource; overflow flags; joint and per-resource scores."""
    agg = np.zeros((nh, future.shape[1], 2))
    np.add.at(agg, assign, future)
    A = agg.max(axis=1)                    # [nh, 2]
    over = A > CAP                          # [nh, 2]
    g = np.sqrt(np.maximum(hv, 1e-12))
    score_r = (A - hm) / g                  # per-resource host score
    util = agg.mean(axis=1) / CAP           # mean utilisation over the hour
    return A, over, score_r, score_r.max(axis=1), util


def conformal_q(scores, alpha):
    s = np.sort(np.asarray(scores))
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha))) - 1
    # With too few scores for the requested level the exact conformal quantile is +inf
    # (no overcommitment at all). We fall back to the largest observed score; this
    # only happens when the online level falls below 1/(n+1).
    return float(s[min(max(k, 0), n - 1)])


class Policy:
    def __init__(self, kind, alpha):
        self.kind, self.alpha = kind, alpha

    def loads(self, m, u, s, sigma, req, vm_q=None):
        """Return (central, variance-like) per VM for this policy."""
        z = np.zeros_like(m)
        if self.kind == "request":
            return req, z
        if self.kind == "point":
            return m, z
        if self.kind == "vm-cp":
            return u + vm_q, z
        if self.kind == "gauss-cc":
            return m, sigma ** 2
        return m, s ** 2  # host-cp-sep, jhc, jhc-shared

    def k(self):
        if self.kind == "gauss-cc":
            return np.full(2, norm.ppf(1 - self.alpha / 2))
        if self.kind in ("host-cp-sep", "jhc", "jhc-shared"):
            return self.kvec
        return np.zeros(2)


def calibrate_vm_cp(cal_pred, alpha):
    """Per-VM, per-resource CQR offsets: q^r = quantile of (peak - u)."""
    E = np.concatenate([p["peak"] - p["u"] for p in cal_pred])
    return np.array([conformal_q(E[:, r], alpha) for r in range(2)])


def joint_scores(sr, lam):
    """Standardised joint host score: max_r (score^r - mu^r) / lambda^r, lam = (mu [2], lambda [2])."""
    mu, sc = lam
    return ((sr - mu) / sc).max(axis=1)


def calibrate_host(cal_pred, kind, alpha, packing_aware=True, iters=3, rng=None, group=40):
    """Calibrate host multipliers k on calibration epochs.

    kind:
      host-cp-sep  per-resource conformal quantiles at alpha/2 each (Bonferroni)
      jhc-shared   one multiplier for both resources: quantile of max_r score^r
      jhc          standardised joint score max_r (score^r - mu^r) / lambda^r, where on one half
                   of the calibration hosts mu^r is the median of score^r and lambda^r the gap
                   between its (1-alpha) quantile and the median; the joint quantile q is taken
                   on the other half, and k^r = mu^r + q * lambda^r.
    packing_aware: score hosts that the policy packs itself (fixed-point iteration on k);
    otherwise score random groups of `group` VMs.
    Returns k [2], the joint scores used for online updates, and (mu, lambda).
    """
    rng = rng or np.random.default_rng(0)
    k = np.full(2, 2.0)
    lam = (np.zeros(2), np.ones(2))
    for _ in range(iters if packing_aware else 1):
        Sr = []
        for p in cal_pred:
            if packing_aware:
                a, nh, hm, hv = ffd(p["m"], p["s"] ** 2, k)
            else:
                n = len(p["m"])
                a = rng.permutation(n) % max(1, n // group)
                nh = a.max() + 1
                hm = np.zeros((nh, 2)); hv = np.zeros((nh, 2))
                np.add.at(hm, a, p["m"]); np.add.at(hv, a, p["s"] ** 2)
            _, _, sr, _, _ = host_outcomes(a, nh, p["future"], hm, hv)
            Sr.append(sr)
        Sr = np.concatenate(Sr)
        if kind == "jhc":
            half = rng.permutation(len(Sr)) < len(Sr) // 2
            mu = np.median(Sr[half], axis=0)
            sc = np.array([max(conformal_q(Sr[half, r], alpha) - mu[r], 1e-3) for r in range(2)])
            lam = (mu, sc)
            S = joint_scores(Sr[~half], lam)
            k = mu + conformal_q(S, alpha) * sc
        elif kind == "jhc-shared":
            S = Sr.max(axis=1)
            k = np.full(2, conformal_q(S, alpha))
        else:
            S = Sr
            k = np.array([conformal_q(Sr[:, r], alpha / 2) for r in range(2)])
    return k, S, lam
