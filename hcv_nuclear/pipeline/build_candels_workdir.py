"""Combine the CANDELS field downloads (fetch_candels_hcv.sh) into WORKDIR/summary.pkl and WORKDIR/lc.pkl,
the inputs of tde_yield.py, proof_numbers.py, hcv_rule_calib.py and marginal_bound.py.
usage: python build_candels_workdir.py WORKDIR"""
import glob, sys
import pandas as pd
wd = sys.argv[1]
S = pd.concat([pd.read_csv(f).assign(field=f.split("/")[-1].split("_")[0]) for f in glob.glob(f"{wd}/*_hcvsummary.csv")])
S = S.drop_duplicates(["MatchID", "Filter"])
L = pd.concat([pd.read_csv(f) for f in glob.glob(f"{wd}/*_hcv.csv")]).drop_duplicates(["MatchID", "Filter", "ImageName"])
S.to_pickle(f"{wd}/summary.pkl"); L.to_pickle(f"{wd}/lc.pkl")
print(len(S), "summary rows;", len(L), "light-curve points")
