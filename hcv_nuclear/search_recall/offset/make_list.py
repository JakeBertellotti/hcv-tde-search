"""Real candidate list of the robust all-nuclei search (V4, step 3): rank real CANDELS galaxy nuclei by the robust
flare-fit dchi2 among those with >= 2 points at >= 3 sigma and chi2red < CMAX; keep the top N.
usage: python make_list.py REAL_BACKGROUND3.csv N CMAX OUT.csv"""
import sys
import pandas as pd
B = pd.read_csv(sys.argv[1]); n = int(sys.argv[2]); cmax = float(sys.argv[3])
P = B[(B.nsup >= 2) & (B.chi2redr < cmax)].sort_values("dchi2r", ascending=False).head(n)
P.to_csv(sys.argv[4], index=False)
print(len(P), "candidates; HCV-flagged among them:", int(P.hcv.sum()), "| dchi2r threshold", round(P.dchi2r.min(), 1))
