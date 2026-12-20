#!/bin/bash
# Aggregate the sampled Alibaba container_usage to 5-minute means per container, in one streaming pass.
# Output CSV: cid,step,cpu_sum,mem_sum,count (rows of one cid,step can repeat across flushes; sum them)
set -euo pipefail
zcat "$1" | awk -F, 'BEGIN{OFS=","}
  $1 ~ /^c_/ && $3 != "" && $4 != "" && $5 != "" {
    k = substr($1,3) "," int($3/300); sc[k] += $4; sm[k] += $5; n[k]++
    if (++rows % 5000000 == 0) { for (x in n) print x, sc[x], sm[x], n[x]; delete sc; delete sm; delete n }
  }
  END { for (x in n) print x, sc[x], sm[x], n[x] }' > "$2"
