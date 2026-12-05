"""Joint calibration of our HCV detection rule against the real HCV flags.

Runs exactly the detection step of tde_yield.py (HCV re-cleaning -> MAD, chi2 -> z-score against the same peer
threshold table; flagged if z > Z, chi2 > 3, >= 5 points kept) on every real light curve that the HCV flagged
(FilterDetFlag == 1), with nothing injected. The fraction still flagged is the joint recall r of our rule +
re-cleaning; it replaces the product of the two separately measured factors (0.935 x 0.888).
Reported overall, by instrument x magnitude bin, and for galaxy nuclei only, with Clopper-Pearson 95% lower limits.

usage: python hcv_rule_calib.py WORKDIR OUT.csv [NUCLEI_IDS.csv]
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import beta

wd, out = sys.argv[1:3]
nuc = set(pd.read_csv(sys.argv[3]).MatchID) if len(sys.argv) > 3 else None
here = os.path.dirname(os.path.abspath(__file__))
src = open(f"{here}/tde_yield.py").read()
ns = {}
exec(src[src.index("def clean"):src.index("def bb_fnu_ratio")], {"np": np}, ns)
clean, mad_chi2 = ns["clean"], ns["mad_chi2"]

FT = pd.read_csv(f"{here}/data/hst_filters.csv", comment="#")
LAM = set(FT.hcv_filter)
S = pd.read_pickle(f"{wd}/summary.pkl")
L = pd.read_pickle(f"{wd}/lc.pkl")
S["mb"] = (S.MeanCorrMag * 2).round() / 2
base = S[S.FilterDetFlag != 1]
thr = {}
for (gid, f), g in base.groupby(["GroupID", "Filter"]):
    for mb in np.unique(g.mb):
        b = g.MAD[(g.mb - mb).abs() <= 0.5]
        if len(b) >= 30:
            med = b.median()
            thr[(gid, f, mb)] = (med, 1.4826 * np.median(np.abs(b - med)))
F = S[(S.FilterDetFlag == 1) & S.Filter.isin(LAM)][["MatchID", "Filter", "GroupID"]]
LL = L.merge(F, on=["MatchID", "Filter"])
rows = []
for (mid, f, gid), x in LL.groupby(["MatchID", "Filter", "GroupID"]):
    if len(x) < 5:
        continue
    m = x.CorrMag.values
    key0 = (gid, f, np.round(m.mean() * 2) / 2)
    if key0 not in thr:
        continue
    t = x.MJD.values
    keep = clean(t, m[None, :])
    mad, chi2, nk, mmean = mad_chi2(m[None, :], x.MagErr.values[None, :], keep)
    med, sig = thr.get((gid, f, np.round(mmean[0] * 2) / 2), thr[key0])
    zsc = (mad[0] - med) / sig
    rows.append(dict(MatchID=mid, Filter=f, inst=f.split("_")[0], mag=m.mean(), z=zsc, chi2=chi2[0], nk=nk[0],
                     **{f"det{Z}": bool((zsc > Z) & (chi2[0] > 3) & (nk[0] >= 5)) for Z in (3.0, 3.6, 5.0)}))
R = pd.DataFrame(rows)
R["nucleus"] = R.MatchID.isin(nuc) if nuc is not None else False
R["magbin"] = pd.cut(R.mag, [0, 20, 22, 23, 24, 25, 26, 40], labels=["<20", "20-22", "22-23", "23-24", "24-25", "25-26", ">26"])
R.to_csv(out, index=False)


def cp_lo(k, n, cl=0.95):
    return 0.0 if k == 0 else float(beta.ppf(1 - cl, k, n - k + 1))   # one-sided 95% lower limit


def summ(g, lab):
    n = len(g)
    s = {"group": lab, "n": n}
    for Z in (3.0, 3.6, 5.0):
        k = int(g[f"det{Z}"].sum())
        s[f"r{Z}"] = k / n if n else np.nan
        s[f"r{Z}_lo95"] = cp_lo(k, n) if n else np.nan
    return s


T = [summ(R, "all")]
if nuc is not None:
    T.append(summ(R[R.nucleus], "nuclei"))
for (i, mb), g in R.groupby(["inst", "magbin"], observed=True):
    if len(g) >= 5:
        T.append(summ(g, f"{i} {mb}"))
for i, g in R.groupby("inst"):
    T.append(summ(g, f"{i} all"))
T = pd.DataFrame(T)
T.to_csv(out.replace(".csv", "_summary.csv"), index=False)
pd.set_option("display.width", 200)
print(T.round(3).to_string(index=False))
