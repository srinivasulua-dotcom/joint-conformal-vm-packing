# Joint host-level conformal calibration for forecast-driven VM packing

Code for the paper in preparation (PhD project PHD-2026-001): packing VMs onto
hosts using CPU and memory forecasts, with a calibrated bound on the probability
that a host overflows in **any** resource.

## Idea in one paragraph

Overcommitting hosts saves machines but risks overload. Existing work calibrates
forecasts per VM or per resource (and then sums or Bonferroni-splits the bounds),
or assumes Gaussian errors. We calibrate one **joint host-level score**,
`max_r (A^r - Σ m_i^r) / sqrt(Σ s_i^r²)` where `A^r` is the realised aggregate peak
of resource r on the host, `m` the per-VM median forecasts and `s` their predicted
spreads. A host that satisfies `Σ m^r + k·sqrt(Σ s^r²) ≤ C^r` for both resources
overflows only if its score exceeds `k`, so choosing `k` as the conformal quantile
bounds the overflow rate. Calibration uses hosts packed by the policy itself
(packing-aware), and adaptive conformal inference keeps the rate on target under
drift.

## Layout

| Path | Contents |
|---|---|
| `jcp/data_alibaba.py` | Alibaba 2018 trace loader (per-container CPU cores and memory, 5-min) |
| `jcp/features.py` | Hourly decision epochs, features and realised outcomes |
| `jcp/forecasters.py` | Last-peak, ridge, gradient-boosted quantile, multi-output quantile MLP |
| `jcp/packing.py` | First-Fit Decreasing packing, all risk-control policies, calibration |
| `experiments/fetch_alibaba.sh` | Streams the trace and keeps a deterministic 5% container sample |
| `experiments/prepare_alibaba.py` | Builds the 5-minute array file |
| `experiments/run_packing.py` | Main experiment (all policies, alphas, seeds) |
| `experiments/summarise.py` | Tables and figures from the results |

## Reproduce

```bash
pip install -r requirements.txt
bash experiments/fetch_alibaba.sh
python experiments/prepare_alibaba.py --usage data/raw/container_usage_s5.csv.gz \
    --meta data/raw/container_meta.csv --out data/alibaba_5min.npz
python experiments/run_packing.py --data data/alibaba_5min.npz --out results/alibaba --seeds 0 1 2 3 4
python experiments/summarise.py results/alibaba
```

## Policies compared

| Policy | What it does |
|---|---|
| `request` | Packs by requested resources (no overcommit) |
| `point:*` | Packs by point forecasts of peak usage, no margin |
| `vm-cp` | Per-VM, per-resource conformal upper bounds, summed (as in per-entity calibration) |
| `gauss-cc` | Gaussian chance constraint per resource with Bonferroni split |
| `host-cp-sep` | Host-level conformal per resource with Bonferroni split |
| `jhc` | Proposed joint host-level conformal with packing-aware calibration and ACI |
| `jhc-noaci`, `jhc-randcal` | Ablations |

## Data

Alibaba cluster-trace-v2018 (https://github.com/alibaba/clusterdata). The data are not redistributed here.
