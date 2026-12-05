"""Merge the calibrated-filter and uncalibrated-filter importance samples (sample_targets.py) into one target list
with HT weight wt and inclusion probability pi.  usage: python make_targets_all.py RUN_DIR"""
import sys
import pandas as pd
rd = sys.argv[1]
a = pd.read_csv(f"{rd}/targets_cal.csv")[["MatchID", "wt", "pi"]]
b = pd.read_csv(f"{rd}/targets_uncal.csv"); b["pi"] = 1 / b.wt
pd.concat([a, b[["MatchID", "wt", "pi"]]]).to_csv(f"{rd}/targets_all.csv", index=False)
print(len(a), "calibrated +", len(b), "uncalibrated targets")
