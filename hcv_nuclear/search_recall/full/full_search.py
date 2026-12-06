"""Step 6: run the V4 robust search on real HCV light curves (no injection).
Same light-curve selection as tde_yield_transfer.py (filters in data/hst_filters.csv, >= 5 points, an HCV peer
threshold exists for (GroupID, filter, 0.5-mag bin)); peer scatter = 1.4826 x median MAD of non-variable peers,
computed from the FULL HCV summary table. Output per source: hcv flag, median CI, dchi2r, chi2redr, nsup, n points.
usage: python full_search.py SUMMARY_ALL.pkl LC.csv OUT.csv [nproc]"""
import os, sys
import numpy as np, pandas as pd
from multiprocessing import Pool
sp, lcf, out = sys.argv[1:4]; NP = int(sys.argv[4]) if len(sys.argv) > 4 else 3
here = os.path.dirname(os.path.abspath(__file__))
src = open(f"{here}/../tde_yield_search3.py").read(); ns = {"np": np, "pd": pd}
exec(src[src.index("TAU = np.array"):src.index("def thesis_select(fl)")], ns)
FT = pd.read_csv(f"{here}/../../data/hst_filters.csv", comment="#"); LAM = set(FT.hcv_filter)
PRE = 730.0
S = pd.read_pickle(sp)
S["mb"] = (S.MeanCorrMag * 2).round() / 2
thr = {}
for (gid, f), g in S[S.FilterDetFlag != 1].groupby(["GroupID", "Filter"]):
    mbs, mads = g.mb.values, g.MAD.values
    for mb in np.unique(mbs):
        b = mads[np.abs(mbs - mb) <= 0.5]
        if len(b) >= 30:
            thr[(gid, f, mb)] = np.median(b)
key = S.set_index(["MatchID", "Filter"]).GroupID.to_dict()
flag = S.set_index(["MatchID", "Filter"]).FilterDetFlag.eq(1).to_dict()
del S


def one(item):
    mid, gl = item
    cur = []
    for f, x in gl.groupby("Filter"):
        if f in LAM and len(x) >= 5:
            k = (key.get((mid, f)), f, np.round(x.CorrMag.mean() * 2) / 2)
            if k in thr:
                cur.append((x.MJD.values, x.CorrMag.values, 1.4826 * thr[k], flag.get((mid, f), False)))
    if not cur:
        return None
    ta = np.concatenate([c[0] for c in cur])
    d, c2, n = ns["flare_fit_robust"]([(c[0], c[1][None, :], c[2]) for c in cur], ta.min() - PRE, ta.max())
    return dict(MatchID=mid, hcv=any(c[3] for c in cur), CI=float(gl.CI.median()), npts=len(ta), nfilt=len(cur),
                dchi2r=float(d[0]), chi2redr=float(c2[0]), nsup=int(n[0]))


if __name__ == "__main__":
    rows = []
    cols = ["MatchID", "Filter", "MJD", "CorrMag", "CI"]
    for chunk in pd.read_csv(lcf, usecols=cols, chunksize=2_000_000):
        rows.append(chunk)
    L = pd.concat(rows); L = L[np.isfinite(L.CorrMag)]
    with Pool(NP) as p:
        res = [r for r in p.imap_unordered(one, L.groupby("MatchID"), chunksize=200) if r]
    O = pd.DataFrame(res); O.to_csv(out, index=False)
    print(len(O), "sources searched;", int(O.hcv.sum()), "HCV-flagged;", int((O.nsup >= 2).sum()), "with >= 2 points at 3 sigma")
