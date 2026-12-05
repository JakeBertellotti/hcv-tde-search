"""HSC v3 summary (CI, KronRadius, NumImages...) for a list of MatchIDs, one MAST query each, cached.
usage: python fetch_summary.py IDS.csv OUT.csv [threads]"""
import csv, io, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
ids_csv, out_csv = sys.argv[1:3]
nthr = int(sys.argv[3]) if len(sys.argv) > 3 else 6
KEEP = ["MatchID", "MatchRA", "MatchDec", "NumFilters", "NumVisits", "NumImages", "StartMJD", "StopMJD",
        "TargetName", "CI", "CI_Sigma", "KronRadius", "KronRadius_Sigma", "Extinction"]
ids = pd.read_csv(ids_csv)["MatchID"].astype(int).tolist()
done = set(pd.read_csv(out_csv)["MatchID"]) if os.path.exists(out_csv) else set()
todo = [i for i in ids if i not in done]
print(len(ids), "ids;", len(todo), "to fetch", flush=True)

def get(mid):
    url = f"https://catalogs.mast.stsci.edu/api/v0.1/hsc/v3/summary/magaper2.csv?MatchID={mid}"
    for a in range(4):
        try:
            txt = urllib.request.urlopen(url, timeout=60).read().decode()
            rows = list(csv.DictReader(io.StringIO(txt)))
            return {k: rows[0].get(k) for k in KEEP} if rows else {"MatchID": mid}
        except Exception:
            time.sleep(3 * (a + 1))
    return None

new = not os.path.exists(out_csv)
with open(out_csv, "a", newline="") as fh, ThreadPoolExecutor(nthr) as ex:
    w = csv.DictWriter(fh, fieldnames=KEEP)
    if new:
        w.writeheader()
    for n, r in enumerate(ex.map(get, todo)):
        if r:
            w.writerow(r)
        if n % 500 == 0:
            fh.flush(); print(n, flush=True)
