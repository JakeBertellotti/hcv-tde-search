"""Worst-case allowance for HCV sources with no calibrated filter (WFPC2, narrow/medium bands, F225W).
Every TDE peaking in the window is counted as flagged (p = 1), so the allowance is the expected number
occurring: W/365.25 * mean_i[inG_i rate(lm_i) e_s(z_i)/(1+z_i)] over donors drawn as in tde_yield_transfer.py,
with the donor filter chosen by the wavelength in the filter name (e.g. F658N -> 658 nm).
Horvitz-Thompson weighted (column wt of the targets file).
usage: python uncal_allowance.py LC.csv TARGETS.csv DONORS.csv OUT.csv"""
import re, sys
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import norm
lc_csv, tg_csv, don_csv, out = sys.argv[1:5]
rng = np.random.default_rng(3)
L = pd.read_csv(lc_csv); T = pd.read_csv(tg_csv).set_index("MatchID")
L = L[L.MatchID.isin(T.index)]
import os
if os.environ.get("UA_ONLY_PREFIX"):   # restrict to these light curves (e.g. WFPC2) and their window
    L = L[L.Filter.str.startswith(os.environ["UA_ONLY_PREFIX"])]
if os.environ.get("UA_CURVES"):   # restrict to listed (MatchID, Filter) light curves, e.g. those with no HCV threshold
    _c = pd.read_csv(os.environ["UA_CURVES"])
    L = L.merge(_c[["MatchID", "Filter"]], on=["MatchID", "Filter"])
D = pd.read_csv(don_csv); D = D[~D.Filter.str.startswith("WFPC2") & np.isfinite(D.CI)]
nm = lambda f: float(re.search(r"F(\d+)", f).group(1)) * (10 if len(re.search(r"F(\d+)", f).group(1)) == 3 else 1)
DF = sorted(D.Filter.unique()); trees = {}
for f in DF:
    d = D[D.Filter == f]; trees[f] = (cKDTree(np.c_[d.MeanCorrMag / 0.25, d.CI / 0.2]), d.inG.values, d.z.values, d.lm.values)
def rate(lm):
    mu = 7.25 + 1.73 * (lm - np.log10(3e10))
    return 3.2e-5 * 10 ** (-0.41 * (lm - 10)) * (norm.cdf((8 - mu) / 0.17) - norm.cdf((5 - mu) / 0.17))
fp = lambda z: 0.056 * (1 + z) ** 5.910 * np.exp(-1.814 * (1 + z))
al = np.linspace(1, 2, 201)[:, None]; Ee = np.linspace(10, 100, 201)[:, None]
EVO = {"none": lambda z: 1.0 + 0 * z, "kochanek": lambda z: (1 + z) ** -2.32,
       "karmen_full_max": lambda z: (1 + z) ** 1.8 * (1 + 99 * fp(z)) / (1 + 99 * fp(0.0)) * (1 + z) ** -2.32,
       "karmen_galaxy_max": lambda z: (1 + z) ** 1.8 * (1 + 99 * fp(z)) / (1 + 99 * fp(0.0))}
rows = []
for mid, g in L.groupby("MatchID"):
    if len(g) < 5 or not np.isfinite(g.CI.median()): continue
    ref = g.Filter.value_counts().index[0]; x = g[g.Filter == ref]
    df = min(DF, key=lambda h: abs(np.log(nm(h) / nm(ref))))
    tree, dG, dz, dlm = trees[df]
    _, nn = tree.query([x.CorrMag.mean() / 0.25, g.CI.median() / 0.2], k=50)
    pick = nn[rng.integers(0, 50, 200)]; inG = dG[pick] == 1
    z = np.where(inG, dz[pick], 1.0); lm = np.where(inG, dlm[pick], 10.0)
    w = np.where(inG, rate(lm) / (1 + z), 0.0)
    W = g.MJD.max() - g.MJD.min() + 730.0
    r = {"MatchID": mid, "ref_filter": ref, "f_inG": inG.mean(), "window_d": W, "wt": T.wt[mid]}
    for s, ev in EVO.items(): r[f"allow_{s}"] = W / 365.25 * (w * ev(z)).mean()
    rows.append(r)
R = pd.DataFrame(rows); R.to_csv(out, index=False)
print(len(R), "sources;", (R.filter(like="allow_").mul(R.wt, axis=0)).sum().round(4).to_dict())
