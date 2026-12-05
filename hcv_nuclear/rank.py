"""
Rank nuclear HCV variables: TDE score = ln Bayes factor (TDE vs best other model) + ln(host weight).

Quality flags:
  colour      : >= 2 bands with a >= 3 sigma image (a temperature is constrained)
  T_at_limit  : fitted TDE temperature sits on a prior bound (colour not TDE-like)
  L_at_limit  : fitted TDE luminosity sits on a prior bound
Known labels (HCV expert artifacts, Milliquas AGN, catalogued SNe, user verdicts) are attached
to check the model outcomes.

usage: python rank.py FITS.csv PRIOR.csv TESTSET_FINAL.csv USER_OBJECTS.csv OUT.csv
"""
import sys

import numpy as np
import pandas as pd

fits_csv, prior_csv, test_csv, user_csv, out_csv = sys.argv[1:6]
f = pd.read_csv(fits_csv)
p = pd.read_csv(prior_csv)
t = pd.read_csv(test_csv)
u = pd.read_csv(user_csv)
keep = ["MatchID", "ra", "dec", "TargetName", "CI", "KronRadius", "z_best", "z_spec", "lmass", "uvj", "field",
        "host_weight", "host_info"]
d = f.merge(p[[c for c in keep if c in p]], on="MatchID", how="left")
d["host_weight"] = d["host_weight"].fillna(1.0)
d["host_info"] = d["host_info"].fillna("none")
d["known_label"] = d["MatchID"].map(t.set_index("MatchID")["label"])
d["user_label"] = d["MatchID"].map(u.set_index("match_id")["known"].fillna("") + " / " + u.set_index("match_id")["verdict"].fillna(""))
fit = d["status"] == "fitted"
lo, hi = np.log10(1.2e4), np.log10(5e4)
d["T_at_limit"] = fit & ((d["tde_logT"] - lo < 0.01) | (hi - d["tde_logT"] < 0.01))
d["L_at_limit"] = fit & ((d["tde_logL"] - 42.5 < 0.02) | (45.5 - d["tde_logL"] < 0.02))
d["colour"] = d["n_bands_ge3"] >= 2
d["tde_score"] = np.where(fit, d["lnBF_TDE"] + np.log(d["host_weight"]), np.nan)
d = d.sort_values("tde_score", ascending=False)
d.to_csv(out_csv, index=False)

print("objects:", len(d), "| fitted (>=1 image at >=5 sigma):", int(fit.sum()))
print("\nbest model among fitted:\n", d.loc[fit, "best"].value_counts().to_string())
print("\nbest model vs known label (fitted objects):")
print(pd.crosstab(d.loc[fit, "known_label"].fillna("unlabelled"), d.loc[fit, "best"]).to_string())
cols = ["MatchID", "tde_score", "lnBF_TDE", "host_weight", "best", "P_TDE", "P_SN", "P_AGN", "P_ARTIFACT", "n", "n_bands",
        "n_bands_ge3", "max_sig", "tde_logT", "tde_logL", "tde_z", "z_used", "T_at_limit", "L_at_limit", "uvj", "lmass",
        "TargetName", "known_label", "user_label"]
pd.set_option("display.width", 300)
pd.set_option("display.max_colwidth", 30)
print("\nTop 25:")
print(d[cols].head(25).round(2).to_string(index=False))
