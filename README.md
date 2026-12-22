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
| `jhc-dec` | Decision-level calibration (JHC-D): multiplier set from the replayed overflow of placed calibration hosts, conformal-risk-control style |
| `ctrl` | Online feedback controller on the same host-level margin |
| `jhc-noaci`, `jhc-randcal` | Ablations |

## Run on Google Colab

Open `colab/run_paper2.ipynb` in Colab (File > Open notebook > GitHub, paste this repository's URL). Part A rebuilds every table and figure from the stored results in a few minutes; Part B reruns the experiments from the public traces.

## Data

Alibaba cluster-trace-v2018 (https://github.com/alibaba/clusterdata). The data are not redistributed here.

## Full experiment grid (paper version)

```bash
# Google 2019 cell a: stream all 12,085 usage shards (~440 GB transfer, ~1 h), then build the dataset
python experiments/fetch_google2019.py --out data/raw --workers 6
python experiments/fetch_google2019.py --out data/raw --table events
python experiments/prepare_google2019.py --parts data/raw/google_a_full --events data/raw/google_a_events --out data/google2019_5min.npz
# host shape mixes from machine events
mkdir -p data/raw/me
curl -L -o data/raw/me/me2011.csv.gz https://storage.googleapis.com/clusterdata-2011-2/machine_events/part-00000-of-00001.csv.gz
curl -L -o data/raw/me/me2019.parquet.gz https://storage.googleapis.com/clusterdata_2019_a/machine_events-000000000000.parquet.gz
gunzip -f data/raw/me/me2019.parquet.gz
python experiments/add_fleet.py --npz data/google2011_5min.npz --events data/raw/me/me2011.csv.gz
python experiments/add_fleet.py --npz data/google2019_5min.npz --events data/raw/me/me2019.parquet
# all settings, 5 seeds each (main, mixed hosts, incremental)
experiments/run_all.sh google2011 data/google2011_5min.npz 1 2
EXTRA="--max_vms 4000" experiments/run_all.sh google2019 data/google2019_5min.npz 1 2
experiments/run_all.sh alibaba data/alibaba_5min.npz 0 2
python experiments/tables.py results paper/tables
python experiments/figures.py results figures
```

## Decision-level calibration, significance and sensitivity (revised version)

```bash
DATA=data experiments/run_dec.sh 4          # JHC, JHC-D, controller in 6 settings, 5 seeds -> results/dec
DATA=data experiments/run_dec_sens.sh 4     # sensitivity on Google 2011, incremental -> results/dec_sens
python experiments/analyse_dec.py           # block-bootstrap CIs, Wilcoxon tests, run times -> results/dec_summary.csv
python experiments/tables_dec.py            # paper/tables/dec.tex, dec_paired.tex, runtime.tex
python experiments/analyse_dec_sens.py      # paper/tables/dec_sens.tex
python experiments/figure_dec.py            # paper/figs/fig_dec_frontier.png
```

