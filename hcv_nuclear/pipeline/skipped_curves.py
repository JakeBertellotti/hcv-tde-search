"""Light curves that cannot be simulated: >= 5 points in a calibrated filter but fewer than 30 unflagged peers in
their field / filter / 0.5-mag bin, so no HCV threshold exists (same rule as tde_yield.py). They get P_det = 1 in
the bound (proof_numbers.py for CANDELS, uncal_allowance.py with UA_CURVES for the whole HCV).
usage: python skipped_curves.py WORKDIR [WORKDIR ...]   -> WORKDIR/skipped_curves.csv"""
import os, sys
import numpy as np, pandas as pd
here = os.path.dirname(os.path.abspath(__file__))
LAM = set(pd.read_csv(f"{here}/../data/hst_filters.csv", comment="#").hcv_filter)


def skipped(S, L):
    S = S.copy(); S["mb"] = (S.MeanCorrMag * 2).round() / 2
    base = S[S.FilterDetFlag != 1]; thr = set()
    for (gid, f), g in base.groupby(["GroupID", "Filter"]):
        for mb in np.unique(g.mb):
            if ((g.mb - mb).abs() <= 0.5).sum() >= 30:
                thr.add((gid, f, mb))
    key = S.set_index(["MatchID", "Filter"]).GroupID.to_dict()
    c = L[L.Filter.isin(LAM)].groupby(["MatchID", "Filter"]).agg(n=("CorrMag", "size"), m=("CorrMag", "mean")).reset_index()
    c = c[c.n >= 5]
    c["ok"] = [(key.get((a, b)), b, np.round(m * 2) / 2) in thr for a, b, m in zip(c.MatchID, c.Filter, c.m)]
    return c


for wd in sys.argv[1:]:
    c = skipped(pd.read_pickle(f"{wd}/summary.pkl"), pd.read_pickle(f"{wd}/lc.pkl"))
    src = c.groupby("MatchID").ok.agg(["any", "all"])
    print(wd, "curves >= 5 pts:", len(c), "skipped:", (~c.ok).sum(), "| sources all-skipped:", (~src["any"]).sum())
    c[~c.ok].to_csv(f"{wd}/skipped_curves.csv", index=False)
