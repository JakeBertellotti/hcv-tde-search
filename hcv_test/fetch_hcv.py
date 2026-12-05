"""Fetch HCV light curves (CorrMag + MagErr per camera_filter) for a list of MatchIDs.
usage: python fetch_hcv.py IDS.csv(match_id column) OUT.csv [NTHREADS]"""
import io
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd


def get(mid):
    url = f"https://catalogs.mast.stsci.edu/api/v0.1/hsc/v3/hcv.csv?MatchID={mid}&pagesize=5000"
    for attempt in range(4):
        try:
            return pd.read_csv(io.StringIO(urllib.request.urlopen(url, timeout=120).read().decode()))
        except Exception:  # noqa
            time.sleep(5 * (attempt + 1))
    return pd.DataFrame()


ids = pd.read_csv(sys.argv[1])["match_id"].drop_duplicates().tolist()
with ThreadPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 6) as ex:
    frames = list(ex.map(get, ids))
df = pd.concat(frames, ignore_index=True)
df.to_csv(sys.argv[2], index=False)
print(f"{df['MatchID'].nunique()} of {len(ids)} objects, {len(df)} rows")
