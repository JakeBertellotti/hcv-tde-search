"""Fetch HCV light curves (MAST hsc/v3 hcv) for a list of MatchIDs, one query each, resumable.
usage: python fetch_lc.py IDS.csv [IDS2.csv ...] OUT.csv [threads]"""
import csv, io, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
args = sys.argv[1:]
nthr = int(args[-1]) if args[-1].isdigit() else 8
if args[-1].isdigit(): args = args[:-1]
out = args[-1]
ids = pd.concat([pd.read_csv(a, usecols=["MatchID"]) for a in args[:-1]]).MatchID.astype(int).unique().tolist()
done = set(pd.read_csv(out, usecols=["MatchID"]).MatchID) if os.path.exists(out) else set()
todo = [i for i in ids if i not in done]
print(len(ids), "ids;", len(todo), "to fetch", flush=True)
COLS = ["MatchID", "Filter", "MJD", "ImageName", "Mag", "CorrMag", "MagErr", "CI", "D"]
def get(mid):
    url = f"https://catalogs.mast.stsci.edu/api/v0.1/hsc/v3/hcv.csv?MatchID={mid}"
    for a in range(5):
        try:
            return list(csv.DictReader(io.StringIO(urllib.request.urlopen(url, timeout=90).read().decode())))
        except Exception:
            time.sleep(3 * (a + 1))
    return None
new = not os.path.exists(out)
fail = 0
with open(out, "a", newline="") as fh, ThreadPoolExecutor(nthr) as ex:
    w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
    if new: w.writeheader()
    for n, rows in enumerate(ex.map(get, todo)):
        if rows is None: fail += 1; continue
        w.writerows(rows)
        if n % 1000 == 0: fh.flush(); print(n, "failed", fail, flush=True)
print("done; failed", fail)
