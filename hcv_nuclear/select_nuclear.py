"""
Select HCV variables that are the nuclei of (background) galaxies.

  * extragalactic sky (|b| > 20 deg, outside M31/M33/LMC/SMC/NGC4258/M101) - done upstream
  * the HSC source is extended: CI >= 1.4 (point sources are ~1.0-1.1 in ACS/WFC3)
  * not inside a resolved nearby galaxy or star cluster: at most 2 other HCV variables within 20"
    (crowded resolved fields produce many variable stars and blended clumps)
  * compact enough to be a distant galaxy: KronRadius <= 3"

usage: python select_nuclear.py EXTRAGAL_VARS.csv SUMMARY.csv ALL_VARS.csv OUT.csv
"""
import sys

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord

ev_csv, sm_csv, all_csv, out_csv = sys.argv[1:5]
ev = pd.read_csv(ev_csv)
sm = pd.read_csv(sm_csv).drop_duplicates("MatchID")
allv = pd.read_csv(all_csv).groupby("MatchID")[["RA", "Dec"]].first().reset_index()
d = ev.merge(sm, on="MatchID", how="left")
print("extragalactic variables:", len(d), " with summary:", d["CI"].notna().sum())

ca = SkyCoord(allv["RA"].values * u.deg, allv["Dec"].values * u.deg)
cd = SkyCoord(d["ra"].values * u.deg, d["dec"].values * u.deg)
_, idx, _, _ = cd.search_around_sky(ca, 20 * u.arcsec)     # (index into ca, index into cd)
d["n_var_20as"] = np.bincount(idx, minlength=len(d)) - 1     # minus itself

sel = (d["CI"] >= 1.4) & (d["n_var_20as"] <= 2) & (d["KronRadius"] <= 3.0)
print("CI >= 1.4:", int((d["CI"] >= 1.4).sum()), " + isolated:", int(((d["CI"] >= 1.4) & (d["n_var_20as"] <= 2)).sum()),
      " + KronRadius <= 3\":", int(sel.sum()))
out = d[sel].copy()
out.to_csv(out_csv, index=False)
print(out["TargetName"].value_counts().head(30).to_string())
