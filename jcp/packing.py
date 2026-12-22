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

CAP = np.array([96.0, 100.0])  # reference host capacity (cores, memory units); set per dataset
FLEET = None  # optional [L,2] cyclic sequence of host shapes opened in turn (heterogeneous hosts)


def set_capacity(cpu, mem):
    global CAP
    CAP = np.array([float(cpu), float(mem)])


def set_fleet(shapes, shares, length=200, seed=0):
    """Heterogeneous hosts: new hosts take shapes from a fixed shuffled sequence with the given shares."""
    global FLEET
    if shapes is None:
        FLEET = None
        return
    shares = np.asarray(shares, float) / np.sum(shares)
    counts = np.floor(shares * length).astype(int)
    counts[np.argsort(-(shares * length - counts))[: length - counts.sum()]] += 1
    seq = np.repeat(np.arange(len(shapes)), counts)
    np.random.default_rng(seed).shuffle(seq)
    FLEET = np.asarray(shapes, float)[seq]


def host_caps(n, start=0):
    """Capacities of hosts start..start+n-1 in opening order."""
    if FLEET is None:
        return np.tile(CAP, (n, 1))
    return FLEET[(start + np.arange(n)) % len(FLEET)]


def new_host_cap(opened, m, v, k):
    """Shape of the next host to open: the next shape in the fleet sequence, unless the VM alone
    would violate the constraint on it; then the smallest fleet shape on which it fits (or the largest)."""
    cap = host_caps(1, opened)[0]
    if FLEET is None or np.all(m + k * np.sqrt(v) <= cap):
        return cap
    shapes = np.unique(FLEET, axis=0)
    shapes = shapes[np.argsort(shapes.sum(axis=1))]
    fit = [c for c in shapes if np.all(m + k * np.sqrt(v) <= c)]
    return fit[0] if fit else shapes[-1]


def first_fit(items, size_m, size_v, k, assign, hm, hv, caps, nh, opened):
    """Place `items` (in the given order) first-fit into open hosts, opening new ones as needed.
    hm, hv, caps are preallocated [n_max,2]; returns the new host count and opened-host counter."""
    for i in items:
        if nh:
            fm = hm[:nh] + size_m[i]
            fv = hv[:nh] + size_v[i]
            ok = np.all(fm + k * np.sqrt(fv) <= caps[:nh], axis=1)
            j = int(np.argmax(ok)) if ok.any() else -1
        else:
            j = -1
        if j < 0:
            j = nh
            caps[j] = new_host_cap(opened, size_m[i], size_v[i], k)
            opened += 1
            nh += 1
        hm[j] += size_m[i]
        hv[j] += size_v[i]
        assign[i] = j
    return nh, opened


def ffd(size_m, size_v, k, cap=None):
    """First-Fit Decreasing from scratch. size_m [n,2] central loads, size_v [n,2] variance-like terms, k [2].
    Returns assign, nh, hm, hv, caps (capacity of each opened host)."""
    n = len(size_m)
    order = np.argsort(-(size_m / CAP).max(axis=1))
    hm = np.zeros((n, 2)); hv = np.zeros((n, 2)); caps = np.zeros((n, 2))
    assign = np.empty(n, dtype=np.int64)
    nh, _ = first_fit(order, size_m, size_v, k, assign, hm, hv, caps, 0, 0)
    return assign, nh, hm[:nh], hv[:nh], caps[:nh]


MIGRATION_BUDGET = 0.02  # default per-epoch consolidation budget (fraction of VMs)


class Incremental:
    """Incremental placement across epochs: VMs stay on their host unless the host violates the
    packing constraint under the new forecasts; then the largest VMs are evicted (migrated) until it
    fits. New and evicted VMs are placed first-fit decreasing into open hosts, then new hosts. Empty
    hosts are closed. Host shapes persist for the life of a host."""

    def __init__(self, budget=None):
        budget = MIGRATION_BUDGET if budget is None else budget
        self.where = {}      # vm id -> host key
        self.cap = {}        # host key -> capacity
        self.opened = 0
        self.budget = budget  # consolidation: at most this fraction of VMs migrated per epoch to drain hosts

    def step(self, ids, size_m, size_v, k):
        n = len(ids)
        keys = sorted({self.where[v] for v in ids if v in self.where})
        hidx = {h: j for j, h in enumerate(keys)}
        nmax = len(keys) + n
        hm = np.zeros((nmax, 2)); hv = np.zeros((nmax, 2)); caps = np.zeros((nmax, 2))
        for h, j in hidx.items():
            caps[j] = self.cap[h]
        assign = np.full(n, -1, dtype=np.int64)
        for i, v in enumerate(ids):
            if v in self.where:
                assign[i] = hidx[self.where[v]]
        stay = assign >= 0
        np.add.at(hm, assign[stay], size_m[stay]); np.add.at(hv, assign[stay], size_v[stay])
        nh = len(keys)
        migrated = 0
        bad = np.where(np.any(hm[:nh] + k * np.sqrt(hv[:nh]) > caps[:nh], axis=1))[0]
        for j in bad:
            mem = np.where(assign == j)[0]
            mem = mem[np.argsort(-(size_m[mem] / caps[j]).max(axis=1))]
            for i in mem:
                if np.all(hm[j] + k * np.sqrt(np.maximum(hv[j], 0)) <= caps[j]):
                    break
                hm[j] -= size_m[i]; hv[j] -= size_v[i]; assign[i] = -1; migrated += 1
        todo = np.where(assign < 0)[0]
        todo = todo[np.argsort(-(size_m[todo] / CAP).max(axis=1))]
        nh, self.opened = first_fit(todo, size_m, size_v, k, assign, hm, hv, caps, nh, self.opened)
        # consolidation: drain the emptiest hosts into the others while the migration budget lasts
        left = int(self.budget * n)
        load = (hm[:nh] / caps[:nh]).max(axis=1)
        for j in np.argsort(load):
            mem = np.where(assign == j)[0]
            if len(mem) == 0 or len(mem) > left:
                continue
            trial_m, trial_v = hm.copy(), hv.copy()
            trial_m[j] = np.inf  # host j is not a target
            dest = []
            for i in mem[np.argsort(-(size_m[mem] / CAP).max(axis=1))]:
                ok = np.all(trial_m[:nh] + size_m[i] + k * np.sqrt(trial_v[:nh] + size_v[i]) <= caps[:nh], axis=1)
                if not ok.any():
                    dest = None
                    break
                t = int(np.argmax(ok))
                trial_m[t] += size_m[i]; trial_v[t] += size_v[i]; dest.append((i, t))
            if dest is None:
                continue
            for i, t in dest:
                hm[t] += size_m[i]; hv[t] += size_v[i]; assign[i] = t
            hm[j] = 0; hv[j] = 0
            migrated += len(mem); left -= len(mem)
        # compact: drop empty hosts, remember host shapes under persistent keys
        used = np.unique(assign)
        newkey = {}
        for j in used:
            h = keys[j] if j < len(keys) else ("h", self.opened, int(j))
            newkey[j] = h
            self.cap[h] = caps[j].copy()
        remap = {j: r for r, j in enumerate(used)}
        self.where = {v: newkey[assign[i]] for i, v in enumerate(ids)}
        a2 = np.array([remap[j] for j in assign], dtype=np.int64)
        return a2, len(used), hm[used], hv[used], caps[used], migrated


def host_outcomes(assign, nh, future, hm, hv, caps=None):
    """Realised aggregate peak per host and resource; overflow flags; joint and per-resource scores."""
    caps = host_caps(nh) if caps is None else caps
    agg = np.zeros((nh, future.shape[1], 2))
    np.add.at(agg, assign, future)
    A = agg.max(axis=1)                    # [nh, 2]
    over = A > caps                         # [nh, 2]
    g = np.sqrt(np.maximum(hv, 1e-12))
    score_r = (A - hm) / g                  # per-resource host score
    util = agg.mean(axis=1) / caps          # mean utilisation over the hour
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
        return m, s ** 2  # host-cp-sep, jhc, jhc-shared, jhc-fixed

    def k(self):
        if self.kind == "gauss-cc":
            return np.full(2, norm.ppf(1 - self.alpha / 2))
        if self.kind in ("host-cp-sep", "jhc", "jhc-shared", "ctrl"):
            return self.kvec
        if self.kind == "jhc-fixed":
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


def calibrate_host(cal_pred, kind, alpha, packing_aware=True, iters=3, rng=None, group=40, mode="fresh"):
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
        inc = Incremental() if (packing_aware and mode == "incremental") else None
        for p in cal_pred:
            if inc is not None:
                a, nh, hm, hv, caps_i, _ = inc.step(p["ids"], p["m"], p["s"] ** 2, k)
                _, _, sr, _, _ = host_outcomes(a, nh, p["future"], hm, hv, caps_i)
                Sr.append(sr)
                continue
            if packing_aware:
                a, nh, hm, hv, caps = ffd(p["m"], p["s"] ** 2, k)
            else:
                n = len(p["m"])
                a = rng.permutation(n) % max(1, n // group)
                nh = a.max() + 1
                hm = np.zeros((nh, 2)); hv = np.zeros((nh, 2))
                np.add.at(hm, a, p["m"]); np.add.at(hv, a, p["s"] ** 2)
            if not packing_aware:
                caps = np.tile(CAP, (nh, 1))
            _, _, sr, _, _ = host_outcomes(a, nh, p["future"], hm, hv, caps)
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


def replay_overflow(cal_pred, k, mode="fresh"):
    """Place the calibration epochs with multiplier k exactly as the policy would at test time
    (FFD re-packing, or incremental placement from an empty cluster) and return the realised
    overflow indicator of every host-epoch."""
    inc = Incremental() if mode == "incremental" else None
    flags = []
    for p in cal_pred:
        if inc is None:
            a, nh, hm, hv, caps = ffd(p["m"], p["s"] ** 2, k)
        else:
            a, nh, hm, hv, caps, _ = inc.step(p["ids"], p["m"], p["s"] ** 2, k)
        _, over, _, _, _ = host_outcomes(a, nh, p["future"], hm, hv, caps)
        flags.append(over.any(axis=1))
    return np.concatenate(flags)


def calibrate_decision(cal_pred, alpha, lam, mode="fresh", t_lo=-3.0, t_hi=12.0, iters=12):
    """Decision-level calibration of the JHC multiplier (JHC-D).

    The margin keeps the joint form k(t) = mu + t * lambda. For a candidate t the calibration
    epochs are re-placed with k(t) by the same placement procedure used at test time, and the
    realised host-epoch overflow rate R(t) is measured. Following conformal risk control
    (Angelopoulos et al., 2024) with a {0,1} loss per host-epoch, t is the smallest value with
    (N R(t) + 1) / (N + 1) <= alpha, where N is the number of calibrated host-epochs. Overflow is
    close to non-increasing in t, so t is found by bisection and the upper end of the final
    bracket is returned. Unlike the score quantile, this targets the overflow of hosts as they are
    actually filled, which matters when placement leaves hosts below the constraint.
    Returns k [2], t, and the realised calibration overflow at t.
    """
    mu, sc = lam

    def ok(t):
        f = replay_overflow(cal_pred, mu + t * sc, mode)
        n = len(f)
        return (n * f.mean() + 1) / (n + 1) <= alpha, f.mean()

    good_hi, r_hi = ok(t_hi)
    while not good_hi and t_hi < 200:
        t_lo, t_hi = t_hi, t_hi * 2
        good_hi, r_hi = ok(t_hi)
    good_lo, _ = ok(t_lo)
    if good_lo:
        return mu + t_lo * sc, t_lo, None
    for _ in range(iters):
        mid = 0.5 * (t_lo + t_hi)
        g, r = ok(mid)
        if g:
            t_hi, r_hi = mid, r
        else:
            t_lo = mid
    return mu + t_hi * sc, t_hi, r_hi
