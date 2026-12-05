"""X-ray cross-check of top-ranked objects against HEASARC catalogues (Chandra CSC 2.2, CDF-S 7Ms,
CDF-N 2Ms, AEGIS-XD, C-COSMOS, XMM 5XMM-DR15, eRASS1).
usage: python xray_check.py RANKING.csv N OUT.csv"""
import io, sys, time, urllib.parse, urllib.request
import numpy as np, pandas as pd
from astropy.io.votable import parse_single_table

TABLES = {"csc": 2.0, "chandfs7ms": 2.0, "cdfn2msnew": 2.0, "aegisxdcxo": 2.0, "ccosmoscat": 2.5,
          "xmmssc": 5.0, "erass1main": 15.0}


def tap(q):
    url = "https://heasarc.gsfc.nasa.gov/xamin/vo/tap/sync?" + urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "QUERY": q})
    for a in range(3):
        try:
            return parse_single_table(io.BytesIO(urllib.request.urlopen(url, timeout=180).read())).to_table().to_pandas()
        except Exception as e:  # noqa
            err = e
            time.sleep(5)
    raise err


rk, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
r = pd.read_csv(rk)
r = r[r["status"] == "fitted"].sort_values("tde_score", ascending=False).head(n)
rows = []
for o in r.itertuples():
    for t, rad in TABLES.items():
        q = (f"SELECT * FROM {t} WHERE CONTAINS(POINT('ICRS', ra, dec), "
             f"CIRCLE('ICRS', {o.ra:.6f}, {o.dec:.6f}, {rad / 3600:.6f})) = 1")
        try:
            df = tap(q)
        except Exception as e:  # noqa
            rows.append(dict(MatchID=o.MatchID, table=t, n_match=-1, note=str(e)[:80]))
            continue
        if df.empty:
            rows.append(dict(MatchID=o.MatchID, table=t, n_match=0))
            continue
        x = df.iloc[0]
        sep = 3600 * np.hypot((x["ra"] - o.ra) * np.cos(np.radians(o.dec)), x["dec"] - o.dec)
        keys = [c for c in df.columns if any(k in c.lower() for k in ("flux", "var", "lum", "name", "hr", "redshift", "class", "type"))]
        rows.append(dict(MatchID=o.MatchID, table=t, n_match=len(df), sep_arcsec=round(sep, 2),
                         note="; ".join(f"{k}={x[k]}" for k in keys[:12])))
pd.DataFrame(rows).to_csv(out, index=False)
d = pd.DataFrame(rows)
print(d[d["n_match"] != 0].to_string(index=False))
print("\nobjects with any X-ray counterpart:", d.loc[d["n_match"] > 0, "MatchID"].nunique(), "of", r["MatchID"].nunique())
