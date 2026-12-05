"""Combine the full-HCV summary pages (fetch_hcv_summary_all.sh) into DIR/summary_all.pkl (+ pos_all.pkl with
galactic latitude per source).  usage: python build_summary_all.py DIR"""
import glob, sys
import numpy as np, pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
d = sys.argv[1]
S = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{d}/sum_*.csv"))], ignore_index=True)
S = S.drop_duplicates(["MatchID", "Filter"])
S.to_pickle(f"{d}/summary_all.pkl")
print(len(S), S.MatchID.nunique(), "sources", S.GroupID.nunique(), "groups; flagged light curves", (S.FilterDetFlag == 1).sum())
p = S.groupby("MatchID")[["RA", "Dec"]].first()
p["b"] = SkyCoord(p.RA.values * u.deg, p.Dec.values * u.deg).galactic.b.deg
p.to_pickle(f"{d}/pos_all.pkl")
