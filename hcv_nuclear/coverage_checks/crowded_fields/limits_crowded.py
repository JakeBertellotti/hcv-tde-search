"""COVERAGE CHECK (separate copy of marginal_bound.py): whole-HCV limits for all scenarios with the density cut
extended past 3x (10x, 30x, 100x, no cut). The CANDELS-calibrated transfer is applied unchanged in crowded fields.

Upper limits with the rate and the HCV-rule recall marginalised, and HT sampling error included.

Changes from the deterministic bound in proof_numbers.py / the whole-HCV 3x computation:
 1. Gamma_0 is not fixed at its upper 68% value (4.0e-5). The limit uses the predictive distribution
    P(N <= n) = E[Pois(n; mu(Gamma_0, r))] over Gamma_0 ~ Yao+2023 3.2 (+0.8, -0.6) e-5, taken as a split normal
    (mode 3.2, sigma_- = 0.6, sigma_+ = 0.8, truncated at 0); a log-normal (median 3.2, sigma_ln = ln(4.0/3.2))
    is also run and the larger limit kept. The mass slope -0.41 has no quoted uncertainty in Yao+2023 (it follows
    from the observed phi ~ M_BH^-0.25), so it is held fixed.
 2. The recall of our HCV rule is not one average (0.935 x 0.888). It is measured per instrument x magnitude bin
    (hcv_rule_calib.py: our full detection step run on the real HCV flags), and each galaxy/source is divided by the
    recall of the bin of its *worst* simulated light curve. Bins with < 20 flags use the instrument's lowest
    well-measured bin; WFPC2 pools
    CANDELS and whole-sample flags. Each bin's recall is drawn from Beta(k + 1/2, n - k + 1/2).
 3. The whole-HCV Horvitz-Thompson sum is raised by 2 standard errors.
Everything else is as before: Z = 3.0, maximal evolution, x1.05 window, x1.055 wavelength, 1/0.84 transfer,
no-threshold light curves always flagged.

usage: python marginal_bound.py CANDELS_WD YIELD_PREFIX WHOLE_WD WHOLE_PREFIX PROOF_NUMBERS.json OUT.json
"""
import json, sys
import numpy as np, pandas as pd
from scipy.stats import poisson

cwd, cpre, wwd, wpre, pn, out = sys.argv[1:7]
J = json.load(open(pn))
here = __import__("os").path.abspath(__import__("os").path.dirname(__file__) + "/../..")   # main folder, read only
FT = pd.read_csv(f"{here}/data/hst_filters.csv", comment="#")
LAMS = set(FT.hcv_filter)
rng = np.random.default_rng(11)
NS = 40000
WIN, LAMF, TR, CMAX = 1.05, 1.055, 1 / 0.84, 87.0
EDGES = [0, 20, 22, 23, 24, 25, 26, 40]
LABS = ["<20", "20-22", "22-23", "23-24", "24-25", "25-26", ">26"]

# ---------------- recall tables ----------------
Cc = pd.read_csv(f"{here}/results/tde_yield/rule_calib_candels.csv")
Cw = pd.read_csv(f"{here}/results/tde_yield/whole_hcv/rule_calib_whole.csv")


def table(C, wfpc2_pool):
    C = C.copy()
    C["mb"] = pd.cut(C.mag, EDGES, labels=LABS).astype(str)
    t = {}
    for inst, g in C.groupby("inst"):
        tot = (int(g["det3.0"].sum()), len(g))
        if inst == "WFPC2":
            tot = wfpc2_pool
        good = {mb: (int(g[g.mb == mb]["det3.0"].sum()), int((g.mb == mb).sum())) for mb in LABS if (g.mb == mb).sum() >= 20}
        # bins with < 20 flags fall back to the instrument's lowest well-measured bin (or its total if none)
        fall = min(good.values(), key=lambda kn: kn[0] / kn[1]) if good else tot
        for mb in LABS:
            t[inst + "|" + mb] = wfpc2_pool if inst == "WFPC2" else good.get(mb, fall)
    for mb in LABS:
        t.setdefault("WFPC2|" + mb, wfpc2_pool)
    return t


wp = pd.concat([Cc[Cc.inst == "WFPC2"], Cw[Cw.inst == "WFPC2"]])
wpool = (int(wp["det3.0"].sum()), len(wp))
TAB = {"candels": table(Cc, wpool), "whole": table(Cw, wpool)}


def assign(wd, ids, tab):
    """bin of the worst simulated light curve of each source"""
    L = pd.read_pickle(f"{wd}/lc.pkl")
    L = L[L.MatchID.isin(ids) & L.Filter.isin(LAMS)]
    c = L.groupby(["MatchID", "Filter"]).agg(n=("CorrMag", "size"), m=("CorrMag", "mean")).reset_index()
    c = c[c.n >= 5]
    sk = pd.read_csv(f"{wd}/skipped_curves.csv")[["MatchID", "Filter"]].assign(sk=1)
    c = c.merge(sk, how="left", on=["MatchID", "Filter"])
    c = c[c.sk.isna()]
    c["key"] = [f.split("_")[0] + "|" + str(b) for f, b in zip(c.Filter, pd.cut(c.m, EDGES, labels=LABS))]
    c["r"] = [tab[k][0] / tab[k][1] for k in c.key]
    w = c.loc[c.groupby("MatchID").r.idxmin()].set_index("MatchID")
    return w.key


def sample_r(tab):
    keys = sorted(set(tab.values()))
    draws = {kn: rng.beta(kn[0] + 0.5, kn[1] - kn[0] + 0.5, NS) for kn in keys}
    return {k: draws[v] for k, v in tab.items()}


RS = {k: sample_r(v) for k, v in TAB.items()}
G = {"split": np.where(rng.uniform(size=NS) < 0.6 / 1.4, 3.2 - np.abs(rng.normal(0, 0.6, NS)),
                       3.2 + np.abs(rng.normal(0, 0.8, NS))),
     "lognormal": 3.2 * np.exp(rng.normal(0, np.log(4.0 / 3.2), NS))}
G["split"] = np.maximum(G["split"], 0.0)
# split normal: P(left) = s-/(s- + s+) so the density is continuous at the mode

# ---------------- CANDELS ----------------
R = pd.read_csv(f"{cwd}/{cpre}_per_galaxy.csv")
fp = lambda z: 0.056 * (1 + z) ** 5.910 * np.exp(-1.814 * (1 + z))
z = R.z.values
koch = (1 + z) ** -2.32
Kmax = (1 + z) ** 1.8 * (1 + 99 * fp(z)) / (1 + 99 * fp(0.0))
FM = {"kochanek": koch, "none": np.ones_like(z), "karmen_full": Kmax * koch, "karmen_galaxy": Kmax}
c = (R.rate * R.window_d / 365.25 / (1 + R.z)).values          # at Gamma_0 = 3.2e-5
kc = assign(cwd, R.MatchID, TAB["candels"]).reindex(R.MatchID).values

# ---------------- whole HCV (3x cut, non-CANDELS) ----------------
W = pd.read_csv(f"{wwd}/{wpre}_per_source.csv").set_index("MatchID")
T = pd.read_csv(f"{wwd}/targets_all.csv").set_index("MatchID")
A = pd.read_csv(f"{wwd}/skip_allow.csv").set_index("MatchID")
S = pd.read_pickle(f"{wwd}/../summary_all.pkl")[["MatchID", "GroupID"]].drop_duplicates("MatchID").set_index("MatchID").GroupID
Dn = pd.read_csv(f"{wwd}/group_density.csv", index_col=0).dens_mean


# ---- per-field galaxy cap for fields beyond 3x (galaxy_cap.py rule: a field holds at most area x rho_max galaxy
# nuclei; rho_max = 99th pct CANDELS monitored-galaxy density, from the main cap_result.json). Sources in fields
# <= 3x are left exactly as in the main result.
_SA = pd.read_pickle(f"{wwd}/../summary_all.pkl")[["MatchID", "GroupID", "RA", "Dec"]].drop_duplicates("MatchID")
_c10 = 10 / 3600
_SA["cx"] = np.floor(_SA.RA * np.cos(np.radians(_SA.Dec)) / _c10).astype(np.int64); _SA["cy"] = np.floor(_SA.Dec / _c10).astype(np.int64)
AREA = _SA.drop_duplicates(["GroupID", "cx", "cy"]).groupby("GroupID").size() * (10 / 60) ** 2
RHO_MAX = json.load(open(f"{wwd}/cap_result.json"))["rho_max"]
_g = S.reindex(T.index); _d = _g.map(Dn) / CMAX
_fin = W.f_inG.reindex(T.index).fillna(A.f_inG.reindex(T.index)).fillna(1.0)
_EG = (T.wt * _fin).groupby(_g).sum()
_scf = np.minimum(1.0, AREA.reindex(_EG.index).fillna(0) * RHO_MAX / _EG.where(_EG > 0))
SCL = pd.Series(np.where(_d.values <= 3.0, 1.0, _g.map(_scf).fillna(1.0).values), index=T.index)
CAP = False


def whole_ids(cut):
    d = S.reindex(T.index).map(Dn)
    return T.index[(d <= cut * CMAX).values]


kw_all = assign(wwd, W.index, TAB["whole"])
MW = {"kochanek": "kochanek", "none": "none", "karmen_full": "karmen_full_max", "karmen_galaxy": "karmen_galaxy_max"}


def mu_draws(s, gname, cut=3.0, whole=True):
    g = G[gname] / 3.2
    # CANDELS simulated part, grouped by recall bin
    y = c * FM[s] * R["p_hcv_z3.0"].values * WIN * LAMF
    mu = np.zeros(NS)
    for k in pd.unique(kc[y > 0]):
        mu += y[kc == k].sum() / RS["candels"][k]
    mu += J[f"skip_allowance_{s}"] / 1.25                     # stored at 4.0e-5 -> 3.2e-5
    if whole:
        ids = whole_ids(cut)
        yw = W[f"hcv_{MW[s]}_z3.0"].reindex(ids).fillna(0) * WIN * LAMF * TR
        kk = kw_all.reindex(ids)
        wt, pi = T.wt[ids], T.pi[ids]
        rp = pd.Series({k: TAB["whole"][k][0] / TAB["whole"][k][1] for k in TAB["whole"]})
        al = A[f"allow_{MW[s]}"].reindex(ids).fillna(0) * TR
        if CAP:
            yw = yw * SCL[ids].values; al = al * SCL[ids].values
        ypt = yw / kk.map(rp).fillna(1.0).values + al         # point-recall contribution, for the HT error
        se = np.sqrt(((1 - pi) / pi ** 2 * ypt ** 2).sum())
        tot = (wt * ypt).sum()
        infl = 1 + 2 * se / tot if tot > 0 else 1.0
        mw = np.zeros(NS)
        for k in pd.unique(kk[yw > 0].dropna()):
            mw += (wt * yw)[(kk == k).values].sum() / RS["whole"][k]
        mw += (wt * al).sum()
        mu += mw * infl
    return mu * g


def limits(mu):
    o = {}
    for cl, lab in [(0.95, "q95"), (0.9973, "q9973")]:
        n = 0
        while np.mean(poisson.cdf(n, mu)) < cl:
            n += 1
        o[lab] = n
    o["P_le_q95"] = float(np.mean(poisson.cdf(o["q95"], mu)))
    o["mu_median"], o["mu_mean"] = float(np.median(mu)), float(mu.mean())
    return o


res = {"recall_bins": TAB, "wfpc2_pool": wpool}
_y = c * R["p_hcv_z3.0"].values
_rp = {k: v[0] / v[1] for k, v in TAB["candels"].items()}
res["r_eff_candels"] = float(_y.sum() / sum(_y[i] / _rp[k] for i, k in enumerate(kc) if _y[i] > 0))
_ids = whole_ids(3.0); _yw = W["hcv_none_z3.0"].reindex(_ids).fillna(0); _kk = kw_all.reindex(_ids); _wt = T.wt[_ids]
_rpw = pd.Series({k: v[0] / v[1] for k, v in TAB["whole"].items()})
res["r_eff_whole"] = float((_wt * _yw).sum() / (_wt * _yw / _kk.map(_rpw)).sum())
_C = pd.concat([Cc, Cw]); res["joint_recall_candels_all"] = [int(Cc["det3.0"].sum()), len(Cc)]
res["joint_recall_candels_nuclei"] = [int(Cc[Cc.nucleus]["det3.0"].sum()), int(Cc.nucleus.sum())]
res["joint_recall_whole"] = [int(Cw["det3.0"].sum()), len(Cw)]
for s in []:
    for dom, wh in [("candels", False), ("whole", True)]:
        L1 = {gn: limits(mu_draws(s, gn, whole=wh)) for gn in G}
        pick = max(L1, key=lambda gn: (L1[gn]["q95"], L1[gn]["q9973"]))
        res[f"{dom}_{s}"] = dict(adopted=L1[pick], prior=pick, **{gn: L1[gn] for gn in G})
        print(f"{dom:8s} {s:14s} " + " | ".join(f"{gn}: 95% {L1[gn]['q95']} (P={L1[gn]['P_le_q95']:.3f}), 99.73% {L1[gn]['q9973']}, "
                                                f"mean mu {L1[gn]['mu_mean']:.2f}" for gn in G))
for s in FM:
    for cut in [3, 10, 30, 100, 1e9]:
        L1 = {gn: limits(mu_draws(s, gn, cut=cut)) for gn in G}
        pick = max(L1, key=lambda gn: (L1[gn]["q95"], L1[gn]["q9973"]))
        res[f"whole_{s}_cut{cut:g}"] = dict(adopted=L1[pick], n_src=int(len(whole_ids(cut))))
        print(s, cut, len(whole_ids(cut)), L1[pick]["q95"], L1[pick]["q9973"], round(L1[pick]["mu_mean"], 2), flush=True)
CAP = True
for s in FM:
    L1 = {gn: limits(mu_draws(s, gn, cut=1e9)) for gn in G}
    pick = max(L1, key=lambda gn: (L1[gn]["q95"], L1[gn]["q9973"]))
    res[f"whole_{s}_all_capped"] = dict(adopted=L1[pick])
    print("capped, no cut:", s, L1[pick]["q95"], L1[pick]["q9973"], round(L1[pick]["mu_mean"], 2), flush=True)
res["rho_max"] = RHO_MAX; res["n_fields_capped_beyond3x"] = int(((_scf < 1) & (_g.map(Dn).groupby(_g).first() / CMAX > 3).reindex(_scf.index)).sum())
json.dump(res, open(out, "w"), indent=1, default=float)
