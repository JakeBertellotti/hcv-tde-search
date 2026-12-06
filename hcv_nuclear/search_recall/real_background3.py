"""(step 3 version: adds the robust-fit statistics of tde_yield_search3.py)
Real CANDELS light curves (no injection), every galaxy nucleus of the tde_yield sample, same light curves as the
simulation (calibrated filters, >= 5 points, HCV threshold exists): thesis V0, V1, and the template-fit statistics.
usage: python real_background3.py CANDELS_WORKDIR PER_GALAXY.csv OUT.csv"""
import os, sys
import numpy as np, pandas as pd
wd, pg, out = sys.argv[1:4]
here = os.path.dirname(os.path.abspath(__file__))
src = open(f"{here}/tde_yield_search3.py").read()
ns = {"np": np, "pd": pd}
exec(src[src.index("X_BASE, X_HI"):src.index("Lg = L[L.MatchID")], ns)
FT = pd.read_csv(f"{here}/data/hst_filters.csv", comment="#"); LAM = set(FT.hcv_filter)
S = pd.read_pickle(f"{wd}/summary.pkl"); L = pd.read_pickle(f"{wd}/lc.pkl")
S["mb"] = (S.MeanCorrMag * 2).round() / 2
base = S[S.FilterDetFlag != 1]; thr = {}
for (gid, f), g in base.groupby(["GroupID", "Filter"]):
    for mb in np.unique(g.mb):
        b = g.MAD[(g.mb - mb).abs() <= 0.5]
        if len(b) >= 30:
            thr[(gid, f, mb)] = b.median()
key = S.set_index(["MatchID", "Filter"]).GroupID.to_dict()
flag = S.set_index(["MatchID", "Filter"]).FilterDetFlag.eq(1).to_dict()
G = pd.read_csv(pg).set_index("MatchID")
PRE = 730.0
rows = []
for mid, gl in L[L.MatchID.isin(G.index)].groupby("MatchID"):
    cur = []
    for f, x in gl.groupby("Filter"):
        if f in LAM and len(x) >= 5 and (key.get((mid, f)), f, np.round(x.CorrMag.mean() * 2) / 2) in thr:
            cur.append((x.MJD.values, x.CorrMag.values, x.MagErr.values, x.CI.values, x.D.values, flag.get((mid, f), False),
                        1.4826 * thr[(key.get((mid, f)), f, np.round(x.CorrMag.mean() * 2) / 2)]))
    if not cur:
        continue
    ta = np.concatenate([c[0] for c in cur])
    dch, chr_ = ns["flare_fit"]([(c[0], c[1][None, :], c[2][None, :]) for c in cur], ta.min() - PRE, ta.max())
    dr, crr, nsu = ns["flare_fit_robust"]([(c[0], c[1][None, :], c[6]) for c in cur], ta.min() - PRE, ta.max())
    hcv = any(c[5] for c in cur)
    ok = G.CI[mid] > 1.5 and ta.max() - ta.min() > 30
    v0 = bool(ok and hcv and ns["thesis_select"](cur)[2]); v1 = bool(ok and hcv and ns["thesis_select_v1"]([c[:6] for c in cur]))
    rows.append(dict(MatchID=mid, hcv=hcv, v0=v0, v1=v1, dchi2=dch[0], chi2red=chr_[0], dchi2r=dr[0], chi2redr=crr[0], nsup=int(nsu[0])))
O = pd.DataFrame(rows); O.to_csv(out, index=False)
print("galaxy nuclei:", len(O), "| HCV-flagged:", int(O.hcv.sum()), "| V0 selected:", int(O.v0.sum()), "| V1 selected:", int(O.v1.sum()))
