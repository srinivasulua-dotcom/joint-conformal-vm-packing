#!/usr/bin/env bash
# Decision-calibrated JHC (JHC-D) against JHC and the feedback controller in every setting, 5 seeds.
#   DATA=<folder with *_5min.npz> experiments/run_dec.sh [P]
set -u
P=${1:-4}; DATA=${DATA:-data}
export OMP_NUM_THREADS=1
mkdir -p results/dec
jobs_list=(
 "google2011 $DATA/google2011_5min.npz fresh"
 "google2011-incr-hetero $DATA/google2011_5min.npz incremental --hetero"
 "google2019 $DATA/google2019_5min.npz fresh --max_vms 4000"
 "google2019-incr-hetero $DATA/google2019_5min.npz incremental --hetero --max_vms 4000"
 "alibaba $DATA/alibaba_5min.npz fresh"
 "alibaba-incr $DATA/alibaba_5min.npz incremental"
)
for spec in "${jobs_list[@]}"; do
  set -- $spec; name=$1; npz=$2; mode=$3; shift 3
  for s in 0 1 2 3 4; do
    python experiments/run_packing.py --data "$npz" --out results/dec/$name --seeds $s --tag _s$s --mode $mode \
      --configs dec --models hgb-q "$@" > results/dec/$name.log_s$s 2>&1 &
    while [ "$(jobs -rp | wc -l)" -ge "$P" ]; do sleep 5; done
  done
done
wait
echo all done
