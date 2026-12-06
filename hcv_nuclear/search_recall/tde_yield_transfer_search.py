"""
SEARCH-RECALL COPY (step 5; main tde_yield_transfer.py untouched): adds the V4 robust template fit
(flare_fit_robust from tde_yield_search3.py) for every injected TDE with >= 2 points at >= 4 sigma -> OUT_mc.csv.gz
(per-draw weights for the four rate scenarios), and the same statistic on every target's REAL light curve
-> OUT_real.csv (the background that sets the number of sources to inspect).
Whole-HCV transfer of the CANDELS TDE yield (option 1).
Every HCV-tested light curve outside the calibration set is a target. Its redshift, stellar mass and
whether it is a monitored galaxy nucleus at all (inG) are unknown; they are drawn, independently for each
Monte Carlo TDE, from CANDELS donors (data/candels_donors.csv, build_donors.py) that HCV tested in the
nearest-pivot CANDELS filter and that are nearest in (MeanCorrMag/0.25, CI/0.2) [k = TR_K, default 50].
Everything else - epochs, CorrMag, MagErr, HCV threshold table, cleaning, detection rule, TDE model,
rates - is exactly as in tde_yield.py (helpers copied verbatim).
Per target and scenario s:  occ_s = W/365.25 * mean_i[inG_i rate(lm_i) e_s(z_i)/(1+z_i)],
                            hcv_s(Z) = W/365.25 * mean_i[... * det_i(Z)].
env: TR_FIELD_OUT=f  -> leave-one-field-out: targets = field f only, donors = the other fields.
     TR_TARGETS=csv  -> only these MatchIDs (column MatchID; optional column wt = 1/inclusion prob).
usage: python tde_yield_transfer_search.py WORKDIR DONORS.csv OUT_PREFIX [N_MC]
"""
import os, sys
import numpy as np
import pandas as pd
from astropy.cosmology import Planck18
from scipy.spatial import cKDTree

wd, donors_csv, out = sys.argv[1:4]
NMC = int(sys.argv[4]) if len(sys.argv) > 4 else 200
rng = np.random.default_rng(42)
PRE_D = 730.0
KNN = int(os.environ.get("TR_K", 50))
FOUT = os.environ.get("TR_FIELD_OUT")
S = pd.read_pickle(f"{wd}/summary.pkl")
L = pd.read_pickle(f"{wd}/lc.pkl")
here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
Y4 = pd.read_csv(f"{here}/data/yao2023_table4.csv", comment="#")
_FT = pd.read_csv(f"{here}/data/hst_filters.csv", comment="#")
LAM = dict(zip(_FT.hcv_filter, _FT.pivot_A))
EEF = dict(zip(_FT.hcv_filter, _FT.ee_magaper2))
D = pd.read_csv(donors_csv)
D = D[D.Filter.isin(LAM) & np.isfinite(D.CI) & np.isfinite(D.MeanCorrMag)]
if FOUT:
    D = D[D.field != FOUT]
    S = S[S.field == FOUT] if "field" in S else S
S_full = S
# --- 2. HCV threshold tables -------------------------------------------------------------------
S["mb"] = (S.MeanCorrMag * 2).round() / 2
base = S[S.FilterDetFlag != 1]
thr = {}
for (gid, f), g in base.groupby(["GroupID", "Filter"]):
    for mb in np.unique(g.mb):
        b = g.MAD[(g.mb - mb).abs() <= 0.5]
        if len(b) >= 30:
            med = b.median()
            thr[(gid, f, mb)] = (med, 1.4826 * np.median(np.abs(b - med)))
key = S.set_index(["MatchID", "Filter"]).GroupID.to_dict()


def clean(t, m):
    """HCV outlier rejection: Theil-Sen line, drop |res| > 3 sigma0. m: (NMC, n). Returns mask."""
    n = len(t)
    i, j = np.triu_indices(n, 1)
    ok = np.abs(t[j] - t[i]) > 0.5
    if ok.sum() == 0:
        return np.ones_like(m, bool)
    i, j = i[ok], j[ok]
    slope = np.median((m[:, j] - m[:, i]) / (t[j] - t[i]), axis=1)[:, None]
    icpt = np.median(m - slope * t[None, :], axis=1, keepdims=True)
    res = m - icpt - slope * t[None, :]
    s0 = 1.4826 * np.median(np.abs(res - np.median(res, 1, keepdims=True)), 1, keepdims=True)
    return np.abs(res) <= 3 * np.maximum(s0, 1e-6)


def mad_chi2(m, e, keep):
    mm = np.where(keep, m, np.nan)
    k = keep.sum(-1)
    med = np.nanmedian(mm, axis=-1, keepdims=True)
    mad = np.nanmedian(np.abs(mm - med), axis=-1)
    w = np.where(keep, 1 / e ** 2, 0)
    mu = (w * np.nan_to_num(mm)).sum(-1, keepdims=True) / w.sum(-1, keepdims=True)
    chi2 = (w * e ** 2 * ((np.nan_to_num(mm) - mu) / e) ** 2).sum(-1) / np.maximum(k - 1, 1)
    return mad, chi2, k, np.nanmean(mm, axis=-1)


def bb_fnu_ratio(lam_rest_A, T):
    """B_nu(lam)/B_nu(4770A) * (4770/lam)... returns L_nu(lam)/L_nu(4770A)."""
    h_k = 1.4388e8  # hc/k in A K
    nu_ratio = 4770.0 / lam_rest_A
    return nu_ratio ** 3 * np.expm1(h_k / (4770.0 * T)) / np.expm1(h_k / (lam_rest_A * T))


def ee(f):
    return EEF[f]


from scipy.stats import norm
R_COL = {"red": 3.7e-5, "green": 7.4e-5, "blue": 1.6e-5}   # Yao+2023 abstract; classes from Yao eqs. 22-23
MBH_MAX = float(__import__("os").environ.get("TDE_MBHMAX", 8.0))       # Hills mass, Karmen+2026 Sec. 2.1


def p_mbh_ok(lm):
    """P(10^5 <= M_BH <= 10^MBH_MAX) from Yao+2023 eq. 5 (logM_BH = 7.25 + 1.73 log(M/3e10), scatter 0.17 dex);
    mass range of TDE-capable BHs from Karmen+2026 eq. 6."""
    mu = 7.25 + 1.73 * (lm - np.log10(3e10))
    return norm.cdf((MBH_MAX - mu) / 0.17) - norm.cdf((5.0 - mu) / 0.17)


def rate_per_gal(lm, uvj, colour=False):
    """Yao+2023 eq. 21 / Fig. 17: 3.2e-5 /gal/yr at 1e10 Msun, scaling as M^-0.41."""
    r0 = R_COL.get(uvj, 3.2e-5) if colour else 3.2e-5
    return r0 * 10 ** (-0.41 * (lm - 10.0)) * p_mbh_ok(lm)


# Yao+2023 g-band LF (dN/dlogL), sampled by inverse CDF
_lg = np.linspace(42.3, 44.7, 2001)          # Yao+2023 lowest LF bin; Lmax = 10^44.7 (Karmen+2026 eq. 2)
_phi = 1 / ((10 ** (_lg - 43.13)) ** 0.26 + (10 ** (_lg - 43.13)) ** 2.58)   # Yao+2023 eq. 16 best fit
_cdf = np.concatenate([[0], np.cumsum(0.5 * (_phi[1:] + _phi[:-1]) * np.diff(_lg))])
_cdf /= _cdf[-1]



here_ = os.path.dirname(os.path.abspath(__file__))
_src = open(f"{here_}/tde_yield_search3.py").read()
_ns = {"np": np, "pd": pd}
exec(_src[_src.index("TAU = np.array"):_src.index("def thesis_select(fl)")], _ns)
flare_fit_robust = _ns["flare_fit_robust"]
flag = S.set_index(["MatchID", "Filter"]).FilterDetFlag.eq(1).to_dict()
MC, REAL = [], []

# --- donors --------------------------------------------------------------------------------------
DF = sorted(D.Filter.unique())
trees = {}
for f in DF:
    d = D[D.Filter == f]
    trees[f] = (cKDTree(np.c_[d.MeanCorrMag / 0.25, d.CI / 0.2]), d.inG.values, d.z.values, d.lm.values)
def donor_filter(f):
    return min(DF, key=lambda g: abs(np.log(LAM[g] / LAM[f])))

zg = np.linspace(0.0, 4.2, 2101)
dlg = Planck18.luminosity_distance(np.maximum(zg, 1e-4)).to_value("cm")
fp = lambda zz: 0.056 * (1 + zz) ** 5.910 * np.exp(-1.814 * (1 + zz))
al = np.linspace(1, 2, 201)[:, None]; Ee = np.linspace(10, 100, 201)[:, None]
_kav = (((1 + zg) ** (0.9 * al)).mean(0) * ((1 + (Ee - 1) * fp(zg)) / (1 + (Ee - 1) * fp(0.0))).mean(0))
_kmx = (1 + zg) ** 1.8 * (1 + 99 * fp(zg)) / (1 + 99 * fp(0.0))
EVO = {"none": lambda z: np.ones_like(z), "kochanek": lambda z: (1 + z) ** -2.32,
       "karmen_full": lambda z: np.interp(z, zg, _kav) * (1 + z) ** -2.32,
       "karmen_galaxy": lambda z: np.interp(z, zg, _kav),
       "karmen_full_max": lambda z: np.interp(z, zg, _kmx) * (1 + z) ** -2.32,
       "karmen_galaxy_max": lambda z: np.interp(z, zg, _kmx)}

tg = None
if os.environ.get("TR_TARGETS"):
    tg = pd.read_csv(os.environ["TR_TARGETS"]).set_index("MatchID")
Lt = L[L.MatchID.isin(S.MatchID.unique() if tg is None else tg.index)]
ci_all = Lt.groupby("MatchID").CI.median()
rows = []
ZS = [3.0, 3.6, 5.0]
for mid, gl in Lt.groupby("MatchID"):
    curves = []
    for f, x in gl.groupby("Filter"):
        if f not in LAM or len(x) < 5:
            continue
        gid = key.get((mid, f))
        if (gid, f, np.round(x.CorrMag.mean() * 2) / 2) not in thr:
            continue
        curves.append((f, gid, x.MJD.values, x.CorrMag.values, x.MagErr.values))
    if not curves or not np.isfinite(ci_all.get(mid, np.nan)):
        continue
    t_all = np.concatenate([c[2] for c in curves])
    t_lo, t_hi = t_all.min() - PRE_D, t_all.max()
    window = t_hi - t_lo
    ref = max(curves, key=lambda c: len(c[2]))
    tree, dG, dz, dlm = trees[donor_filter(ref[0])]
    _, nn = tree.query([ref[3].mean() / 0.25, ci_all[mid] / 0.2], k=KNN)
    pick = nn[rng.integers(0, KNN, NMC)]
    inG = dG[pick] == 1
    z = np.where(inG, dz[pick], 1.0); lm = np.where(inG, dlm[pick], 10.0)
    w = np.where(inG, rate_per_gal(lm, None) / (1 + z), 0.0)
    r = {"MatchID": mid, "ref_filter": ref[0], "donor_filter": donor_filter(ref[0]), "ref_mag": ref[3].mean(),
         "CI": ci_all[mid], "n_filters": len(curves), "n_epochs": len(np.unique(np.round(t_all))),
         "window_d": window, "f_inG": inG.mean()}
    # real light curve: same robust statistic (background)
    pr = [(c[2], c[3][None, :], 1.4826 * thr[(c[1], c[0], np.round(c[3].mean() * 2) / 2)][0]) for c in curves]
    d_, c_, n_ = flare_fit_robust(pr, t_lo, t_hi)
    REAL.append(dict(MatchID=mid, hcv=any(flag.get((mid, c[0]), False) for c in curves), CI=ci_all[mid],
                     dchi2r=float(d_[0]), chi2redr=float(c_[0]), nsup=int(n_[0])))
    sel = np.flatnonzero(w > 0)
    det = {zc: np.zeros(NMC, bool) for zc in ZS}
    nhi = np.zeros(NMC, int)
    if len(sel):
        n = len(sel); zs = z[sel]
        dl = np.interp(zs, zg, dlg)
        t0 = rng.uniform(t_lo, t_hi, n)
        logLg = np.interp(rng.uniform(0, 1, n), _cdf, _lg)
        k = rng.integers(0, len(Y4), n)
        T = 10 ** Y4.logTbb.values[k]
        s_rise = Y4.t_half_rise_d.values[k] / np.sqrt(2 * np.log(2))
        tau = Y4.t_half_decline_d.values[k] / np.log(2)
        ds = {zc: np.zeros(n, bool) for zc in ZS}
        nh = np.zeros(n, int)
        store = []
        for f, gid, t, m, e in curves:
            lam_rest = LAM[f] / (1 + zs)
            Lnu = 10 ** logLg * 4770e-8 / 2.998e10 * bb_fnu_ratio(lam_rest, T)
            fpk = np.where(lam_rest < 1216, 0.0, Lnu * (1 + zs) / (4 * np.pi * dl ** 2) / 3631e-23)
            dt = (t[None, :] - t0[:, None]) / (1 + zs[:, None])
            shape = np.where(dt < 0, np.exp(-0.5 * (dt / s_rise[:, None]) ** 2), np.exp(-dt / tau[:, None]))
            ftde = fpk[:, None] * shape * ee(f)
            fh = 10 ** (-0.4 * m)[None, :]
            ftot = fh + ftde
            mm = -2.5 * np.log10(ftot)
            keep = clean(t, mm)
            mad, chi2, nk, mmean = mad_chi2(mm, e[None, :] * fh / ftot, keep)
            mb = np.round(mmean * 2) / 2
            med0, sig0 = thr[(gid, f, np.round(m.mean() * 2) / 2)]
            zsc = np.array([(mad[i] - thr.get((gid, f, mb[i]), (med0, sig0))[0]) / thr.get((gid, f, mb[i]), (med0, sig0))[1]
                            for i in range(n)])
            for zc in ZS:
                ds[zc] |= (zsc > zc) & (chi2 > 3) & (nk >= 5)
            nh += (ftde / (fh * e[None, :] / 1.0857) >= 4).sum(1)
            store.append((t, mm, 1.4826 * med0))
        q2 = np.flatnonzero(nh >= 2)
        if len(q2):
            dr, crr, nsu = flare_fit_robust([(a[0], a[1][q2], a[2]) for a in store], t_lo, t_hi)
            yr_ = window / 365.25; ii = sel[q2]
            MC.append(pd.DataFrame({"MatchID": mid, "det": ds[3.6][q2], "dchi2r": dr, "chi2redr": crr, "nsup": nsu,
                                    **{f"w_{s_}": yr_ * w[ii] * EVO[s_](z[ii]) / NMC for s_ in
                                       ("kochanek", "none", "karmen_full_max", "karmen_galaxy_max")}}))
        for zc in ZS:
            det[zc][sel] = ds[zc]
        nhi[sel] = nh
    yr = window / 365.25
    for s, ev in EVO.items():
        we = w * ev(z)
        r[f"occ_{s}"] = yr * we.mean()
        for zc in ZS:
            r[f"hcv_{s}_z{zc}"] = yr * (we * det[zc]).mean()
        r[f"found_{s}_z3.6"] = yr * (we * (det[3.6] & (nhi >= 2))).mean() * 0.8
        r[f"any2_{s}"] = yr * (we * (nhi >= 2)).mean()
    if tg is not None and "wt" in tg:
        r["wt"] = tg.wt.get(mid, 1.0)
    rows.append(r)
R = pd.DataFrame(rows)
R.to_csv(f"{out}_per_source.csv", index=False)
pd.concat(MC).to_csv(f"{out}_mc.csv.gz", index=False)
pd.DataFrame(REAL).to_csv(f"{out}_real.csv", index=False)
wt = R.wt if "wt" in R else 1.0
cols = [c for c in R if c.startswith(("occ_", "hcv_", "found_", "any2_"))]
print(len(R), "targets"); print((R[cols].mul(wt, axis=0)).sum().round(4).to_string())
