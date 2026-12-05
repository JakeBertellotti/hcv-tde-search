"""Numbers for the worked examples in the paper (written to JSON).
usage: python worked_example.py PER_GALAXY.csv LC.pkl OUT.json"""
import json, sys
import numpy as np, pandas as pd
from scipy.stats import norm, poisson
from astropy.cosmology import Planck18
R = pd.read_csv(sys.argv[1]); L = pd.read_pickle(sys.argv[2]); out = sys.argv[3]
Y4 = pd.read_csv("data/yao2023_table4.csv", comment="#")
FT = pd.read_csv("data/hst_filters.csv", comment="#"); LAM = dict(zip(FT.hcv_filter, FT.pivot_A)); EE = dict(zip(FT.hcv_filter, FT.ee_magaper2))
R["c"] = R.rate * R.window_d / 365.25 / (1 + R.z)
R["cp"] = R.c * R["p_hcv_z3.6"]
# typical contributing galaxy: z near 1, log M near 10, F814W light curve, p near the median of contributors
cand = R[(R.z.between(0.9, 1.1)) & (R.lmass.between(9.8, 10.2)) & (R["p_hcv_z3.6"] > 0)]
lcf = L[L.MatchID.isin(cand.MatchID) & (L.Filter == "ACS_F814W")].groupby("MatchID").size()
cand = cand[cand.MatchID.isin(lcf[lcf >= 8].index)]
g = cand.iloc[(cand["p_hcv_z3.6"] - cand["p_hcv_z3.6"].median()).abs().argsort().iloc[0]]
x = L[(L.MatchID == g.MatchID) & (L.Filter == "ACS_F814W")]
lm, z = g.lmass, g.z
mu_bh = 7.25 + 1.73 * (lm - np.log10(3e10))
Pb = norm.cdf((8 - mu_bh) / 0.17) - norm.cdf((5 - mu_bh) / 0.17)
Gam = 3.2e-5 * 10 ** (-0.41 * (lm - 10)) * Pb
# flux of a TDE at the LF break with the median Yao temperature
T = 10 ** np.median(Y4.logTbb); Lg = 1.36e43
lam_r = LAM["ACS_F814W"] / (1 + z)
h_k = 1.4388e8
ratio = (4770 / lam_r) ** 3 * np.expm1(h_k / (4770 * T)) / np.expm1(h_k / (lam_r * T))
Lnu_g = Lg * 4770e-8 / 2.998e10
dl = Planck18.luminosity_distance(z).to_value("cm")
fnu = Lnu_g * ratio * (1 + z) / (4 * np.pi * dl ** 2)
m_tde = -2.5 * np.log10(fnu / 3631e-23)
m_ap = m_tde - 2.5 * np.log10(EE["ACS_F814W"])
host = x.CorrMag.mean(); err = x.MagErr.median()
fr = 10 ** (-0.4 * (m_ap - host))
m_tot = host - 2.5 * np.log10(1 + fr)
# Poisson tables
J = json.load(open("results/tde_yield/proof_numbers.json"))
pois = {}
for s in ["kochanek", "none", "karmen_full", "karmen_galaxy"]:
    m = J[f"mu_bound_{s}"]; k = J[f"q95_bound_{s}"]
    pois[s] = {"mu": m, "n": k, "P_le_n": poisson.cdf(k, m), "P_le_nm1": poisson.cdf(k - 1, m) if k > 0 else 0.0}
fp = lambda zz: 0.056 * (1 + zz) ** 5.910 * np.exp(-1.814 * (1 + zz))
W = dict(MatchID=int(g.MatchID), z=z, lm=lm, mu_bh=mu_bh, Pb=Pb, Gam=Gam, window_d=g.window_d, n_epochs=int(g.n_epochs),
         n_f814=len(x), c=g.c, p=g["p_hcv_z3.6"], cp=g.cp, T=T, Lg=Lg, lam_rest=lam_r, bb_ratio=ratio, dl_Mpc=dl / 3.086e24,
         fnu=fnu, m_tde=m_tde, ee=EE["ACS_F814W"], m_ap=m_ap, host=host, err=err, flux_ratio=fr, m_tot=m_tot,
         dm=host - m_tot, snr=(host - m_tot) / err,
         fp0=fp(0.0), fp1=fp(1.0), D1_avg=float(np.mean(2 ** (0.9 * np.linspace(1, 2, 201)))),
         M1_avg=float(np.mean((1 + (np.linspace(10, 100, 201) - 1) * fp(1.0)) / (1 + (np.linspace(10, 100, 201) - 1) * fp(0.0)))),
         D1_max=2 ** 1.8, M1_max=(1 + 99 * fp(1.0)) / (1 + 99 * fp(0.0)), K1=2 ** -2.32,
         cons_factor=1 / 0.935 / 0.888 * 1.05 * 1.055 * 4.0 / 3.2, pois=pois,
         mu_none_hcv3=J["mu_none_p_hcv_z3.0"], mu_cons_none=J["mu_cons_none"])
json.dump(W, open(out, "w"), indent=1, default=float)
for k, v in W.items(): print(k, v)
