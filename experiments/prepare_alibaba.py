"""Build data/alibaba_5min.npz from the Alibaba 2018 trace.

    bash experiments/fetch_alibaba.sh          # streams the trace, keeps a 5% container sample
    python experiments/prepare_alibaba.py --usage data/raw/container_usage_s5.csv.gz \
        --meta data/raw/container_meta.csv --out data/alibaba_5min.npz
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from jcp.data_alibaba import load_meta, load_usage, to_arrays  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--usage", required=True)
ap.add_argument("--meta", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--min_coverage", type=float, default=0.9)
a = ap.parse_args()

meta = load_meta(a.meta)
usage = load_usage(a.usage)
ids, Y, req, t0 = to_arrays(usage, meta, a.min_coverage)
# short gaps (<= 3 steps) are filled forward; longer gaps stay missing and those epochs are skipped
import pandas as pd  # noqa: E402
for r in range(2):
    Y[:, :, r] = pd.DataFrame(Y[:, :, r]).T.ffill(limit=3).T.to_numpy()
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
np.savez_compressed(a.out, Y=Y, req=req, t0=t0, ids=ids)
print(f"{len(ids)} containers, {Y.shape[1]} steps of 5 min, missing {np.isnan(Y).mean():.4f}")
