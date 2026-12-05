#!/bin/bash
# Download the HCV summary table and light curves for the five CANDELS fields (MAST HSC v3 cone searches).
# usage: bash fetch_candels_hcv.sh WORKDIR      -> WORKDIR/{field}_hcvsummary.csv, WORKDIR/{field}_hcv.csv
set -u
mkdir -p "$1" && cd "$1"
B=https://catalogs.mast.stsci.edu/api/v0.1/hsc/v3
fetch(){ n=$1; ra=$2; de=$3; r=$4; for t in hcvsummary hcv; do for i in 1 2 3; do
  curl -s -m 1700 -o ${n}_$t.csv "$B/$t.csv?ra=$ra&dec=$de&radius=$r&pagesize=1000000" && head -c 8 ${n}_$t.csv | grep -q MatchID && break
  sleep 10; done; echo "$n $t $(wc -l < ${n}_$t.csv)"; done; }
fetch goodsn 189.24 62.24 0.20 & fetch goodss 53.14 -27.81 0.20 & fetch cosmos 150.13 2.36 0.25 &
fetch aegis 214.94 52.89 0.40 & fetch uds 34.41 -5.20 0.25 & wait
