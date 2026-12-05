"""Importance sample of whole-HCV sources outside CANDELS for the transfer.
Proxy q (expected flagged TDEs per source, most extreme scenario, Z=3) is the CANDELS leave-one-field-out
transfer result averaged in cells of (donor filter, reference MeanCorrMag in 0.5 mag, NumLC bin) of the
source's reference light curve (calibrated filter with most points). Poisson sampling with inclusion
probability pi = min(1, n * max(q, floor) / sum); Horvitz-Thompson weight wt = 1/pi.
Sources with no calibrated filter form a separate stratum sampled uniformly (n_uncal).
usage: python sample_targets.py SUMMARY_ALL.pkl CANDELS_SUMMARY.pkl LOFO_DIR OUT_DIR [n] [n_uncal]"""
import glob, sys, os
import numpy as np, pandas as pd
sall, scand, lofo, od = sys.argv[1:5]
n = int(sys.argv[5]) if len(sys.argv) > 5 else 40000
n_unc = int(sys.argv[6]) if len(sys.argv) > 6 else 3000
rng = np.random.default_rng(1)
here = os.path.dirname(os.path.abspath(__file__))
FT = pd.read_csv(f"{here}/data/hst_filters.csv", comment="#"); LAM = dict(zip(FT.hcv_filter, FT.pivot_A))
DF = ["ACS_F435W", "ACS_F606W", "ACS_F775W", "ACS_F814W", "ACS_F850LP", "WFC3_F105W", "WFC3_F125W", "WFC3_F140W", "WFC3_F160W"]
dmap = {f: min(DF, key=lambda g: abs(np.log(LAM[g] / LAM[f]))) for f in LAM}
NB = [5, 6, 8, 11, 16, 25, 50, 10 ** 6]

def ref_table(S):
    c = S[S.Filter.isin(LAM)].sort_values(["MatchID", "NumLC"], ascending=[True, False]).drop_duplicates("MatchID")
    c = c.assign(dfil=c.Filter.map(dmap), mb=(c.MeanCorrMag * 2).round() / 2,
                 nb=pd.cut(c.NumLC, NB, right=False, labels=False))
    return c.set_index("MatchID")[["Filter", "dfil", "mb", "nb", "MeanCorrMag", "NumLC", "GroupID"]]

C = pd.read_pickle(scand)
P = pd.concat([pd.read_csv(f) for f in glob.glob(f"{lofo}/lofo_*_per_source.csv")]).set_index("MatchID")
rc = ref_table(C).join(P["hcv_karmen_galaxy_max_z3.0"].rename("y"), how="left").fillna({"y": 0.0})
m3 = rc.groupby(["dfil", "mb", "nb"]).y.mean(); m2 = rc.groupby(["dfil", "mb"]).y.mean(); m1 = rc.groupby("mb").y.mean()

S = pd.read_pickle(sall)
S = S[~S.MatchID.isin(set(C.MatchID))]
rt = ref_table(S)
q = rt.join(m3.rename("q3"), on=["dfil", "mb", "nb"]).join(m2.rename("q2"), on=["dfil", "mb"]).join(m1.rename("q1"), on="mb")
rt["q"] = q.q3.fillna(q.q2).fillna(q.q1).fillna(0.0)
floor = 0.02 * rt.q.mean()
qq = np.maximum(rt.q.values, floor)
pi = np.minimum(1.0, n * qq / qq.sum())
for _ in range(5):        # renormalise after capping
    pi = np.minimum(1.0, pi * n / pi.sum())
take = rng.uniform(size=len(pi)) < pi
T = rt[take].assign(pi=pi[take], wt=1 / pi[take])
T.reset_index().to_csv(f"{od}/targets_cal.csv", index=False)
rt.assign(pi=pi).reset_index().to_csv(f"{od}/population_cal.csv", index=False)
print(f"calibrated population {len(rt)}; proxy total (CANDELS-scaled) {rt.q.sum():.3f}; sampled {take.sum()}; "
      f"pi=1 for {(pi >= 1).sum()}")
unc = np.setdiff1d(S.MatchID.unique(), rt.index.values)
k = min(n_unc, len(unc))
pick = rng.choice(unc, k, replace=False)
pd.DataFrame({"MatchID": pick, "wt": len(unc) / k}).to_csv(f"{od}/targets_uncal.csv", index=False)
print(f"uncalibrated-only population {len(unc)}; sampled {k}")
print("proxy check on CANDELS: sum y", rc.y.sum().round(3))
