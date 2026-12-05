"""
Download per-visit Hubble Legacy Archive cutouts (public) for objects, one per
HSC image covering the object (detections and non-detections).

usage: python hla_cutouts.py HSC_DETAILED.csv OUTDIR SIZE_PIX MATCHID [MATCHID ...]
"""
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

det_csv, outdir, size = sys.argv[1], sys.argv[2], int(sys.argv[3])
ids = [int(x) for x in sys.argv[4:]]
d = pd.read_csv(det_csv)
d = d[d["MatchID"].isin(ids)]
jobs = d.groupby(["MatchID", "ImageName"]).agg(ra=("MatchRA", "first"), dec=("MatchDec", "first")).reset_index()


def get(row):
    path = f"{outdir}/{row.MatchID}/{row.ImageName}.fits"
    if os.path.exists(path) and os.path.getsize(path) > 2880:
        return "cached"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    url = (f"https://hla.stsci.edu/cgi-bin/fitscut.cgi?red={row.ImageName}"
           f"&RA={row.ra:.7f}&Dec={row.dec:.7f}&Size={size}&format=fits")
    for attempt in range(3):
        try:
            data = urllib.request.urlopen(url, timeout=120).read()
            if data[:6] == b"SIMPLE":
                open(path, "wb").write(data)
                return "ok"
            return "not fits"
        except Exception:  # noqa
            time.sleep(5 * (attempt + 1))
    return "failed"


with ThreadPoolExecutor(4) as ex:
    res = list(ex.map(get, jobs.itertuples()))
print(pd.Series(res).value_counts().to_string())
