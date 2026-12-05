#!/bin/bash
# Download the 3D-HST v4.1.5 catalogues (MAST HLSP) for the five CANDELS fields.  usage: bash fetch_3dhst.sh DIR
set -u
mkdir -p "$1" && cd "$1"
for p in AEGIS/aegis COSMOS/cosmos GOODSN/goodsn GOODSS/goodss UDS/uds; do
  curl -s -L --max-time 600 -O https://archive.stsci.edu/missions/hlsp/3d-hst/RELEASE_V4.1.5/${p}_3dhst_v4.1.5_catalogs.tar.gz
done
for f in *.tar.gz; do tar xzf $f; done
