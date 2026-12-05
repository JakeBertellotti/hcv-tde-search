"""Fixed-rate whole-HCV bound (Gamma_0 = 4.0e-5, recall 0.935 x 0.888): CANDELS bound (proof_numbers.json) + HT sum
over non-CANDELS sources in fields <= 3x the densest CANDELS field (simulated yield x window x wavelength x 1/0.84
transfer + skipped-curve allowance). Also the realistic-scenario 95% limit vs. density cut.
The adopted limits (rate and recall marginalised) are in marginal_bound.py.
usage: python whole_3x_final.py RUN_DIR PER_SOURCE.csv PROOF_NUMBERS.json OUT.json"""
import json, sys
import numpy as np, pandas as pd
from scipy.stats import poisson
rd, per, pn, out = sys.argv[1:5]
R = pd.read_csv(per).set_index("MatchID"); T = pd.read_csv(f"{rd}/targets_all.csv").set_index("MatchID")
A = pd.read_csv(f"{rd}/skip_allow.csv").set_index("MatchID")
S = pd.read_pickle(f"{rd}/../summary_all.pkl")[["MatchID", "GroupID"]].drop_duplicates("MatchID").set_index("MatchID").GroupID
Dn = pd.read_csv(f"{rd}/group_density.csv", index_col=0).dens_mean
J = json.load(open(pn))
F = 1 / 0.935 / 0.888 * 1.05 * 1.055 * 4.0 / 3.2; TR = 1 / 0.84; CMAX = 87.0
ids = T.index; g = S.reindex(ids); d = g.map(Dn); keep = (d <= 3 * CMAX)
w, pi = T.wt, T.pi
o = {"cut": "3x CANDELS density (<=261 per arcmin^2)", "n_fields": int(g[keep].nunique()), "n_sources_noncandels": int(w[keep].sum()),
     "wfpc2": "simulated (WFPC2 IHB v9.0 Tables 6.1, 6.7; EE 0.96 upper bound)",
     "n_skip_curves_sample": int(len(pd.read_csv(f"{rd}/skipped_curves.csv"))), "n_skip_sources_sample": int(len(A))}
SC = {"kochanek": ("kochanek", "kochanek"), "none": ("none", "none"), "karmen_full": ("karmen_full", "karmen_full_max"),
      "karmen_galaxy": ("karmen_galaxy", "karmen_galaxy_max")}
k = keep[keep].index


def bnd(ii, m):
    return R[f"hcv_{m}_z3.0"].reindex(ii).fillna(0) * F * TR, A[f"allow_{m}"].reindex(ii).fillna(0) * 1.25 * TR


for s, (c, m) in SC.items():
    yc = R[f"hcv_{c}_z3.6"].reindex(k).fillna(0)
    cen = (w[k] * yc).sum(); se = np.sqrt(((1 - pi[k]) / pi[k] ** 2 * yc ** 2).sum())
    yb, al = bnd(k, m)
    b = (w[k] * yb).sum(); a = (w[k] * al).sum(); seb = np.sqrt(((1 - pi[k]) / pi[k] ** 2 * (yb + al) ** 2).sum())
    tc = cen + J[f"mu_{s}_p_hcv_z3.6"]; tb = b + a + J[f"mu_bound_{s}"]
    o[s] = dict(central_total=tc, se=se, bound_sim=b, skip_allow=a, se_bound_other=seb, candels_bound=J[f"mu_bound_{s}"],
                bound_total=tb, q95=int(poisson.ppf(.95, tb)), q9973=int(poisson.ppf(.9973, tb)))
    print(f"{s:14s} central {tc:.3f}+-{se:.3f} | bound {tb:.2f} -> 95%: {o[s]['q95']}, 99.73%: {o[s]['q9973']}")
sens = {}
for kk in [1.5, 2, 3, 5, 10]:
    ii = T.index[(d <= kk * CMAX).values]; yb, al = bnd(ii, "karmen_full_max")
    sens[str(kk)] = int(poisson.ppf(.95, (T.wt[ii] * (yb + al)).sum() + J["mu_bound_karmen_full"]))
o["sens_realistic_q95"] = sens
json.dump(o, open(out, "w"), indent=1, default=float)
