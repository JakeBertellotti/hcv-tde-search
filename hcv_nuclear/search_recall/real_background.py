"""Run the Schweitzer (2026) automated selection on the REAL CANDELS light curves (no injection): how many HCV-
flagged galaxy nuclei (same galaxy sample as tde_yield) would be selected for manual inspection anyway.
usage: python real_background.py CANDELS_WORKDIR PER_GALAXY.csv OUT.csv"""
import sys
import numpy as np, pandas as pd
wd, pg, out = sys.argv[1:4]
src = open(__import__("os").path.join(__import__("os").path.dirname(__file__), "tde_yield_search.py")).read()
ns = {"np": np}
exec(src[src.index("X_BASE, X_HI"):src.index("Lg = L[L.MatchID")], ns)
S = pd.read_pickle(f"{wd}/summary.pkl"); L = pd.read_pickle(f"{wd}/lc.pkl")
G = pd.read_csv(pg)[["MatchID", "CI", "z"]]
flag = S.set_index(["MatchID", "Filter"]).FilterDetFlag.eq(1).to_dict()
var = set(S[S.FilterDetFlag == 1].MatchID)
rows = []
for mid, gl in L[L.MatchID.isin(set(G.MatchID) & var)].groupby("MatchID"):
    ci = gl.CI.median()
    if ci <= 1.5 or gl.MJD.max() - gl.MJD.min() <= 30:
        rows.append(dict(MatchID=mid, pre=False, rise_fall=False, selected=False)); continue
    fl = [(x.MJD.values, x.CorrMag.values, x.MagErr.values, x.CI.values, x.D.values, flag.get((mid, f), False))
          for f, x in gl.groupby("Filter")]
    p, s_, sel = ns["thesis_select"](fl)
    rows.append(dict(MatchID=mid, pre=p, rise_fall=s_, selected=sel))
O = pd.DataFrame(rows); O.to_csv(out, index=False)
print("HCV-flagged CANDELS galaxy nuclei:", len(O), "| pass pre-filters:", int(O.pre.sum()), "| have [-1,1]:", int(O.rise_fall.sum()),
      "| selected:", int(O.selected.sum()))
