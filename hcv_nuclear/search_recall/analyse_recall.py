"""Recall of the Schweitzer (2026) automated selection on injected TDEs, relative to the TDEs the HCV flags,
for the four rate-evolution scenarios of the main bound; plus the same selection on the real (un-injected) HCV-flagged
CANDELS galaxy nuclei (the background a TDE has to be picked out of).
usage: python analyse_recall.py PER_GALAXY.csv CANDELS_WORKDIR OUT.json"""
import json, sys
import numpy as np, pandas as pd
pg, wd, out = sys.argv[1:4]
R = pd.read_csv(pg)
z = R.z.values
fp = lambda zz: 0.056 * (1 + zz) ** 5.910 * np.exp(-1.814 * (1 + zz))
koch = (1 + z) ** -2.32
Kmax = (1 + z) ** 1.8 * (1 + 99 * fp(z)) / (1 + 99 * fp(0.0))
FM = {"falling (Kochanek)": koch, "constant": np.ones_like(z), "realistic (Karmen max)": Kmax * koch, "extreme (Karmen galaxy)": Kmax}
c = (R.rate * R.window_d / 365.25 / (1 + R.z)).values
res = {"n_galaxies": len(R)}
stages = ["p_hcv_z3.6", "p_thesis_prefilter", "p_thesis_has_rise_fall", "p_thesis", "p_any_2pt_4sig"]
for s, f in FM.items():
    n = {k: float((c * f * R[k]).sum()) for k in stages}
    n["recall_vs_hcv"] = n["p_thesis"] / n["p_hcv_z3.6"]
    n["recall_vs_detectable"] = n["p_thesis"] / n["p_any_2pt_4sig"]
    res[s] = n
    print(f"{s:24s} HCV-flagged {n['p_hcv_z3.6']:.3f} | pre-filters (CI>1.5, >=8 pts, >30 d) {n['p_thesis_prefilter']:.3f} | "
          f"has [-1,1] {n['p_thesis_has_rise_fall']:.3f} | selected {n['p_thesis']:.3f}  -> recall {n['recall_vs_hcv']:.0%} of HCV-flagged, "
          f"{n['recall_vs_detectable']:.0%} of detectable (>=2 pts at 4 sigma: {n['p_any_2pt_4sig']:.3f})")
# recall by redshift, realistic scenario
w = c * FM["realistic (Karmen max)"]
R["zb"] = pd.cut(R.z, [0, 0.5, 1, 1.5, 2, 3, 4])
g = R.assign(h=w * R["p_hcv_z3.6"], t=w * R.p_thesis).groupby("zb", observed=True)[["h", "t"]].sum()
g["recall"] = g.t / g.h
res["recall_by_z_realistic"] = {str(k): float(v) for k, v in g.recall.items()}
print("recall by z (realistic):", g.recall.round(2).to_dict())
json.dump(res, open(out, "w"), indent=1)
