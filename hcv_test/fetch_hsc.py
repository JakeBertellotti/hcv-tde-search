"""Fetch HSC v3 detailed photometry (same columns as used for the user's objects) for a list of MatchIDs.
usage: python fetch_hsc.py IDS.csv(match_id column) OUT.csv [NTHREADS]"""
import io
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

COLS = ("MatchID,ImageID,Det,StartMJD,Filter,Instrument,Detector,MagAper2,MagAuto,FluxAper2,CI,Flags,"
        "MatchRA,MatchDec,SourceRA,SourceDec,ExposureTime,ImageName")


def get(mid):
    url = (f"https://catalogs.mast.stsci.edu/api/v0.1/hsc/v3/detailed.csv?MatchID={mid}"
           f"&columns=[{COLS}]&pagesize=5000")
    for attempt in range(4):
        try:
            return pd.read_csv(io.StringIO(urllib.request.urlopen(url, timeout=120).read().decode()))
        except Exception:  # noqa
            time.sleep(5 * (attempt + 1))
    return pd.DataFrame()


ids = pd.read_csv(sys.argv[1])["match_id"].tolist()
with ThreadPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 4) as ex:
    frames = list(ex.map(get, ids))
df = pd.concat(frames, ignore_index=True)
df.to_csv(sys.argv[2], index=False)
print(f"{df['MatchID'].nunique()} of {len(ids)} objects, {len(df)} rows")
