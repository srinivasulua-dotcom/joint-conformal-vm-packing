#!/usr/bin/env bash
# Sensitivity of JHC, JHC-D and the feedback controller on Google 2011, mixed hosts, incremental
# placement, alpha = 0.05, seeds 0-2: migration budget, controller gain, ACI step and the length
# of the calibration period.
#   DATA=<folder with *_5min.npz> experiments/run_dec_sens.sh [P]
set -u
P=${1:-4}; DATA=${DATA:-data}
export OMP_NUM_THREADS=1
mkdir -p results/dec_sens
variants=(
 "budget0.005 --budget 0.005"
 "budget0.01 --budget 0.01"
 "budget0.05 --budget 0.05"
 "eta0.02 --eta 0.02"
 "eta0.1 --eta 0.1"
 "eta0.2 --eta 0.2"
 "gamma0.001 --gamma 0.001"
 "gamma0.02 --gamma 0.02"
 "cal6 --cal_last 6"
 "cal12 --cal_last 12"
)
for spec in "${variants[@]}"; do
  set -- $spec; name=$1; shift
  for s in 0 1 2; do
    python experiments/run_packing.py --data "$DATA/google2011_5min.npz" --out results/dec_sens/$name \
      --seeds $s --tag _s$s --mode incremental --hetero --alphas 0.05 --configs dec --models hgb-q "$@" \
      > results/dec_sens/$name.log_s$s 2>&1 &
    while [ "$(jobs -rp | wc -l)" -ge "$P" ]; do sleep 5; done
  done
done
wait
echo all done
