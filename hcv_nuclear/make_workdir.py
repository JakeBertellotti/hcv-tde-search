"""Work directory for the whole-HCV transfer: summary.pkl = all HCV light curves in the HCV groups of the
sampled targets (needed for the per-group threshold tables), lc.pkl = the sampled light curves.
usage: python make_workdir.py SUMMARY_ALL.pkl LC_SAMPLE.csv OUTDIR"""
import sys
import pandas as pd
sall, lcs, od = sys.argv[1:4]
L = pd.read_csv(lcs)
S = pd.read_pickle(sall)
g = S[S.MatchID.isin(L.MatchID.unique())].GroupID.unique()
S = S[S.GroupID.isin(g)]
S.to_pickle(f"{od}/summary.pkl"); L.to_pickle(f"{od}/lc.pkl")
print(len(S), "summary rows in", len(g), "groups;", len(L), "measurements of", L.MatchID.nunique(), "sources")
