"""
Compute every number quoted in the CANDELS TDE upper-bound derivation from the yield run outputs.
usage: python proof_numbers.py WORKDIR RUN_PREFIX HOSTS.csv OUT.json
"""
import json
import sys

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from scipy.stats import norm, poisson

wd, pre, hosts_csv, out = sys.argv[1:5]
R = pd.read_csv(f"{wd}/{pre}_per_galaxy.csv")
S = pd.read_pickle(f"{wd}/summary.pkl")
L = pd.read_pickle(f"{wd}/lc.pkl")
H = pd.read_csv(hosts_csv)
K = 200
G0, G0_hi = 3.2e-5, 4.0e-5          # Yao+2023: 3.2 (+0.8, -0.6) e-5 per galaxy per yr
r_Z = {3.0: 0.935, 3.6: 0.908, 5.0: 0.778}   # recall of reconstructed HCV rule (measured)
rho = 0.888                          # fraction of HCV flags surviving our re-cleaning (measured)
win = 1.05                           # window allowance: +1.9 +- 1.1 % measured at 2000 d, bounded by 5 %
lam = 1.055                          # g-band reference wavelength: max factor 1.0545 over 4675-4870 A, Yao Table 4 T

fp = lambda z: 0.056 * (1 + z) ** 5.910 * np.exp(-1.814 * (1 + z))
z = R.z.values
al = np.linspace(1, 2, 201)[:, None]
Ee = np.linspace(10, 100, 201)[:, None]
D_avg = ((1 + z[None]) ** (0.9 * al)).mean(0)
M_avg = ((1 + (Ee - 1) * fp(z[None])) / (1 + (Ee - 1) * fp(0.0))).mean(0)
D_max = (1 + z) ** 1.8
M_max = (1 + 99 * fp(z)) / (1 + 99 * fp(0.0))
koch = (1 + z) ** -2.32
scen = {"none": (np.ones_like(z), np.ones_like(z)),
        "kochanek": (koch, koch),
        "karmen_full": (D_avg * M_avg * koch, D_max * M_max * koch),
        "karmen_galaxy": (D_avg * M_avg, D_max * M_max)}
c = (R.rate * R.window_d / 365.25 / (1 + R.z)).values      # Gamma_g * W_g / (1+z_g)
res = {"n_gal": int(len(R)), "n_gal_rate_pos": int((R.rate > 0).sum()),
       "median_epochs": float(R.n_epochs.median()), "median_window_d": float(R.window_d.median()),
       "sum_c": float(c.sum()), "frac_flare_pts_removed": float((R.frac_flare_pts_rejected * c).sum() / c.sum())}
for s, (fa, fm) in scen.items():
    for col in ["p_hcv_z3.0", "p_hcv_z3.6", "p_hcv_z5.0", "p_found_z3.6", "p_any_2pt_4sig"]:
        p = R[col].values
        res[f"mu_{s}_{col}"] = float((c * fa * p).sum())
        res[f"se_{s}_{col}"] = float(np.sqrt(((c * fa) ** 2 * p * (1 - p) / K).sum()))
    res[f"occ_{s}"] = float((c * fa).sum())
    # conservative bound: Z = 3.0, corrected for rule recall and cleaning retention, window, lambda, Gamma0 upper,
    # evolution at its maximum (alpha = 2, E = 100)
    base = float((c * fm * R["p_hcv_z3.0"].values).sum())
    res[f"mu_cons_{s}"] = base / r_Z[3.0] / rho * win * lam * G0_hi / G0

# Worst-case allowance (P_det <= 1) for light curves that cannot be simulated: >= 5 points in a calibrated filter but
# fewer than 30 comparison sources in their field/filter/magnitude bin, so no HCV threshold can be built
# (skipped_curves.csv in WORKDIR, from the threshold rule in tde_yield.py). WFPC2 is calibrated (IHB v9 Tables 6.1, 6.7).
pos = S.groupby("MatchID")[["RA", "Dec"]].first()
c2 = SkyCoord(H.ra.values * u.deg, H.dec.values * u.deg)
c1 = SkyCoord(pos.RA.values * u.deg, pos.Dec.values * u.deg)
idx, sep, _ = c1.match_to_catalog_sky(c2)
fld = H.field.values[idx]
dra = (H.ra.values[idx] - pos.RA.values) * np.cos(np.radians(pos.Dec.values)) * 3600
dde = (H.dec.values[idx] - pos.Dec.values) * 3600
ra_c, de_c = pos.RA.values.copy(), pos.Dec.values.copy()
for f in np.unique(fld):
    k = (fld == f) & (sep.arcsec < 1.0)
    kk = fld == f
    ra_c[kk] += np.median(dra[k]) / 3600 / np.cos(np.radians(pos.Dec.values[kk]))
    de_c[kk] += np.median(dde[k]) / 3600
idx, sep, _ = SkyCoord(ra_c * u.deg, de_c * u.deg).match_to_catalog_sky(c2)
pos["sep"], pos["z"], pos["lm"], pos["up"] = sep.arcsec, H.z_best.values[idx], H.lmass.values[idx], H.use_phot.values[idx]
gal = pos[(pos.sep <= 0.3) & (pos.up == 1) & (pos.z > 0.05) & (pos.z < 4)]
_sk = pd.read_csv(f"{wd}/skipped_curves.csv")
w2 = L.merge(_sk[["MatchID", "Filter"]], on=["MatchID", "Filter"])
w2 = w2[w2.MatchID.isin(gal.index)]
mu7 = 7.25 + 1.73 * (gal.lm - np.log10(3e10))
gam = G0 * 10 ** (-0.41 * (gal.lm - 10)) * (norm.cdf((8 - mu7) / 0.17) - norm.cdf((5 - mu7) / 0.17))
tw = w2.groupby("MatchID").MJD.agg(lambda t: t.max() - t.min() + 730.0)
gz = gal.loc[tw.index]
cw = (gam.loc[tw.index] * tw / 365.25 / (1 + gz.z)).values
zz = gz.z.values
fmax = {"none": 1, "kochanek": (1 + zz) ** -2.32,
        "karmen_full": (1 + zz) ** 1.8 * (1 + 99 * fp(zz)) / (1 + 99 * fp(0.0)) * (1 + zz) ** -2.32,
        "karmen_galaxy": (1 + zz) ** 1.8 * (1 + 99 * fp(zz)) / (1 + 99 * fp(0.0))}
res["n_gal_skipped"] = int(len(tw)); res["n_curves_skipped"] = int(w2.groupby(["MatchID", "Filter"]).ngroups)
for s, f in fmax.items():
    res[f"skip_allowance_{s}"] = float((cw * f).sum() * G0_hi / G0)
    tot = res[f"mu_cons_{s}"] + res[f"skip_allowance_{s}"]
    res[f"mu_bound_{s}"] = tot
    res[f"q95_bound_{s}"] = int(poisson.ppf(0.95, tot))
    res[f"q997_bound_{s}"] = int(poisson.ppf(0.9973, tot))
    m = res[f"mu_{s}_p_hcv_z3.6"]
    res[f"q95_central_{s}"] = int(poisson.ppf(0.95, m))
    mf = res[f"mu_{s}_p_found_z3.6"]
    res[f"rateUL95_{s}"] = 2.996 / mf
json.dump(res, open(out, "w"), indent=1)
for k, v in res.items():
    print(f"{k:40s} {v:.5g}" if isinstance(v, float) else f"{k:40s} {v}")
