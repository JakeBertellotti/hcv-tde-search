#!/bin/bash
# Download the full HCV summary table (all fields) in pages of 10^6 rows.  usage: bash fetch_hcv_summary_all.sh DIR
set -u
mkdir -p "$1" && cd "$1"
for p in 1 2 3 4 5 6 7 8; do
  for a in 1 2 3 4; do
    curl -s -m 1800 -o sum_$p.csv "https://catalogs.mast.stsci.edu/api/v0.1/hsc/v3/hcvsummary.csv?pagesize=1000000&page=$p" && [ $(wc -l < sum_$p.csv) -gt 1 ] && break
    sleep $((a*20))
  done
  n=$(wc -l < sum_$p.csv); echo "page $p rows $n"
  [ $n -lt 1000001 ] && break
done
