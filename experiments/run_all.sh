#!/usr/bin/env bash
# Run every experiment setting for one trace, seeds in parallel (P at a time).
#   experiments/run_all.sh <trace-name> <npz> [hetero:0/1] [P]
# Settings: fresh (homogeneous, all policies), fresh-hetero, incr-hetero (or incr if not hetero).
set -u
T=$1; NPZ=$2; HET=${3:-0}; P=${4:-2}
export OMP_NUM_THREADS=1
run() {  # out mode extra-args
  local out=$1 mode=$2; shift 2
  for s in 0 1 2 3 4; do
    python experiments/run_packing.py --data "$NPZ" --out "$out" --seeds $s --tag _s$s --mode "$mode" ${EXTRA:-} "$@" \
      > "$out.log_s$s" 2>&1 &
    while [ "$(jobs -rp | wc -l)" -ge "$P" ]; do sleep 5; done
  done
  wait
  python experiments/summarise.py "$out" > /dev/null
  echo "done $out"
}
mkdir -p results
[ "${SKIP_FRESH:-0}" = 1 ] || run results/$T fresh
if [ "$HET" = 1 ]; then
  run results/$T-hetero fresh --hetero --configs core
  run results/$T-incr-hetero incremental --hetero --configs core
else
  run results/$T-incr incremental --configs core
fi
