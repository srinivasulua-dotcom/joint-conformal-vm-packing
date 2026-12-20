#!/bin/bash
# Download Alibaba cluster-trace-v2018 metadata and stream container_usage (~29 GB compressed),
# keeping a deterministic 5% sample of containers (numeric id divisible by 20).
set -euo pipefail
U=https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2018Traces
mkdir -p data/raw && cd data/raw
curl -sO $U/container_meta.tar.gz && tar xzf container_meta.tar.gz
curl -s --retry 5 $U/container_usage.tar.gz | tar -xzO \
  | awk -F, '{n=substr($1,3)+0; if (n%20==0) print}' | gzip -1 > container_usage_s5.csv.gz
