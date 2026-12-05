"""Source surface density of every HCV field (GroupID), used for the crowding cut (density <= 3 x the densest
CANDELS field, 87 per arcmin^2). Density = sources / area of occupied 10" cells.
usage: python group_density.py SUMMARY_ALL.pkl CANDELS_SUMMARY.pkl OUT.csv"""
import sys
import numpy as np, pandas as pd
sall, scand, out = sys.argv[1:4]
S = pd.read_pickle(sall)[["MatchID", "GroupID", "RA", "Dec"]].drop_duplicates("MatchID")
S["cand"] = S.MatchID.isin(set(pd.read_pickle(scand).MatchID))
cell = 10 / 3600
S["cx"] = np.floor(S.RA * np.cos(np.radians(S.Dec)) / cell).astype(np.int64)
S["cy"] = np.floor(S.Dec / cell).astype(np.int64)


def dens(x):
    occ = x.groupby(["cx", "cy"]).size()
    a = len(occ) * (10 / 60) ** 2
    return pd.Series({"n": len(x), "area_arcmin2": a, "dens_mean": len(x) / a, "dens_p90": np.percentile(occ, 90) / (10 / 60) ** 2})


G = S.groupby("GroupID").apply(dens)
print("CANDELS fields:"); print(S[S.cand].groupby("GroupID").apply(dens).round(1).to_string())
G.to_csv(out)
