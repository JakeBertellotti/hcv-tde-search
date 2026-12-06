"""
SEARCH-RECALL COPY v3 (step 3): adds V4, an outlier-robust template fit (peer-scatter errors, most deviant
point dropped, >= 2 points at >= 3 sigma required), columns dchi2r / chi2redr / nsup in OUT_mc.csv.gz.
v2 note: SEARCH-RECALL COPY v2 (step 2): as tde_yield_search.py, plus per injected TDE the statistics of improved selections
(V1: thesis + fading-only light curves; V2/V3: joint flare-vs-constant template fit). Every injected TDE with >= 2
points at >= 4 sigma is written to OUT_mc.csv.gz so that thresholds can be set afterwards against the real background.
Original note: (main script untouched). Adds, for every injected TDE, the automated selection of
E. M. Schweitzer (2026, "Discovery of Tidal Disruption Event Candidates in the Hubble Catalog of Variables",
Pitzer Senior Theses 242, https://scholarship.claremont.edu/pitzer_theses/242; Sec. 4.2-4.4; algorithm design is his,
reimplemented here from the thesis text) and records the probability that it would be selected:
  p_thesis = flagged by the HCV (the thesis searches HCV variables) AND passes the thesis pre-filters and shape selection.
The manual stage (rise/decay times, nuclear position, crowded fields) is not modelled, so p_thesis is an upper limit
for the full thesis search.

Expected number of TDEs in the Hubble Catalog of Variables (HCV), CANDELS fields.

Method (control time with the real catalogue sampling):
 1. Monitored population = every HCV-*tested* light curve (variable or not; MAST hsc/v3 hcv +
    hcvsummary) whose position is within 0.3" of a 3D-HST galaxy (i.e. the HSC source is a
    galaxy nucleus). Each galaxy keeps its real epochs, CorrMag and MagErr in every filter.
 2. HCV detection rule, calibrated on the catalogue itself (FilterDetFlag): in a filter, a
    source is flagged if its MAD exceeds the median MAD of non-variables at the same magnitude
    (same GroupID, filter, +-0.5 mag) by > Z robust sigma AND reduced chi2 > 3. Z=3.6 baseline
    (reproduces ~90% of HCV flags), Z=3 and 5 as systematics.  MAD/chi2 are recomputed exactly as
    HCV does (verified: identical to catalogue values).
 3. Synthetic TDEs: rest-frame blackbody of constant T, Gaussian rise + exponential decline
    (van Velzen+2021 parametrisation), peak nu L_nu at rest 4770 A (g) drawn from the Yao+2023
    luminosity function phi(Lg) ~ [(Lg/Lbk)^0.3 + (Lg/Lbk)^2.6]^-1, Lbk = 10^43.1, 10^42.3-10^44.8.
    Rate per galaxy (Yao+2023 Fig. 17): R_colour x (M/1e10)^-0.41 x g(M), R_colour = 3.7 / 7.4 /
    1.6 e-5 per yr for red (UVJ quiescent) / green / blue (star-forming); g = high-BH-mass
    suppression (1 below 10^10.5, 0.3 to 10^11, 0.03 above); no TDEs below 10^9 Msun (Yao range).
    Optional Kochanek (2016) redshift decline x(1+z)^-2.32 (factor 5 by z=1).
    Flux added to MagAper2 as a point source times the encircled energy in the HSC aperture
    (MagAper2 is NOT aperture corrected; r = 3 px: 0.15" ACS/UVIS, 0.45" IR, 0.30" WFPC2;
    Whitmore+2016); MagErr rescaled by F_host/F_total (background-limited).
 2b. HCV light-curve cleaning (Bonanos+2019 Sec. 3.2) is applied to every injected light curve
    before MAD/chi2: robust (Theil-Sen) linear fit, points > 3 sigma0 from it are discarded, and
    the light curve must keep >= 5 points. NOT modelled: 'potential outliers' flagged through the
    synthetic error (changes of CI, centroid D, MagAper2-MagAuto), which would remove still more
    flare points -> the 'in HCV' numbers are upper limits.
 4. A TDE counts as
      'in HCV'  : flagged by the HCV rule in >= 1 filter
      'found'   : in HCV and >= 2 points with transient S/N >= 4 (our vetting) x 0.8 (pipeline
                  recovery measured by injection into real images)
 5. N = sum_gal R(M) * (window / (1+z)) * P_detect, window = [first epoch - 2 yr, last epoch].

usage: python tde_yield_search3.py WORKDIR HOSTS_3DHST.csv OUT_PREFIX [N_MC]
"""
import sys

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.cosmology import Planck18

wd, hosts_csv, out = sys.argv[1:4]
NMC = int(sys.argv[4]) if len(sys.argv) > 4 else 300
rng = np.random.default_rng(42)
PRE_D = float(__import__("os").environ.get("TDE_PRE_DAYS", 730.0))   # simulated time before the first epoch
SUBSAMPLE = int(__import__("os").environ.get("TDE_SUBSAMPLE", 0))     # 0 = all galaxies

S = pd.read_pickle(f"{wd}/summary.pkl")
L = pd.read_pickle(f"{wd}/lc.pkl")
H = pd.read_csv(hosts_csv)
Y4 = pd.read_csv(__import__("os").path.join(__import__("os").path.dirname(__file__), "data", "yao2023_table4.csv"), comment="#")

_FT = pd.read_csv(__import__("os").path.join(__import__("os").path.dirname(__file__), "data", "hst_filters.csv"), comment="#")
LAM = dict(zip(_FT.hcv_filter, _FT.pivot_A))         # Bohlin 2016 Table 5; WFC3 IHB Tables 6.2 / 7.2
EEF = dict(zip(_FT.hcv_filter, _FT.ee_magaper2))     # Bohlin 2016 Table 8; WFC3 IHB Tables 6.8 / 7.6
# filters without a cited calibration (WFPC2 etc.) are skipped

# --- 1. galaxies -------------------------------------------------------------------------------
pos = S.groupby("MatchID")[["RA", "Dec"]].first()
c2 = SkyCoord(H.ra.values * u.deg, H.dec.values * u.deg)
# Per-field systematic astrometric offset HSC -> 3D-HST (median of pairs within 1"), removed before
# the 0.3" nuclear match. GOODS-S is offset by ~0.3", which otherwise loses half its galaxies.
c1 = SkyCoord(pos.RA.values * u.deg, pos.Dec.values * u.deg)
idx, sep, _ = c1.match_to_catalog_sky(c2)
fld = H.field.values[idx]
dra = (H.ra.values[idx] - pos.RA.values) * np.cos(np.radians(pos.Dec.values)) * 3600
dde = (H.dec.values[idx] - pos.Dec.values) * 3600
ra_c, de_c = pos.RA.values.copy(), pos.Dec.values.copy()
for f in np.unique(fld):
    k = (fld == f) & (sep.arcsec < 1.0)
    oa, od = np.median(dra[k]), np.median(dde[k])
    kk = fld == f
    ra_c[kk] += oa / 3600 / np.cos(np.radians(pos.Dec.values[kk]))
    de_c[kk] += od / 3600
    print(f"astrometric offset {f}: dRA*cos(dec) = {oa:+.3f}\", dDec = {od:+.3f}\" (from {k.sum()} pairs)")
c1 = SkyCoord(ra_c * u.deg, de_c * u.deg)
idx, sep, _ = c1.match_to_catalog_sky(c2)
pos["hid"] = idx
pos["sep"] = sep.arcsec
gal = pos[pos.sep <= 0.3].join(H[["z_best", "lmass", "uvj", "yao_class", "use_phot", "field"]].reset_index(drop=True), on="hid")
gal = gal[gal.use_phot == 1]                     # Skelton+2014: reliable galaxy photometry
if SUBSAMPLE:
    gal = gal.sample(SUBSAMPLE, random_state=7)
gal = gal[(gal.z_best > 0.05) & (gal.z_best < 4.0) & gal.lmass.between(6, 12.5)]
ci = L.groupby("MatchID").CI.median()
gal["CI"] = ci.reindex(gal.index)
print(f"HCV-tested sources: {len(pos)}; on a 3D-HST galaxy (<=0.3\", 0.05<z<4): {len(gal)}; "
      f"of which CI>=1.4 (our nuclear cut): {(gal.CI >= 1.4).sum()}")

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


# ---- E. M. Schweitzer (2026, Pitzer Senior Theses 242) selection, Sec. 4.3-4.4 (his design, our reimplementation) ----------------------------------------
X_BASE, X_HI = 2.0, 3.0          # "a scaling factor of at least X = 2"; X = 3 for points with E_syn outside 2 sigma


def thesis_shape(t, m, e, ci, d):
    """Sec. 4.3: compare point i with i+1, then i+2, then i+3 until a significant change; record a direction
    only when it switches. Change if |dm| > X (e_i + e_j), |dm| > 0.05 and |dm| > range / (2 n).
    E_syn = sqrt((e/med e)^2 + (CI/med CI)^2 + (D/med D)^2): X = 3 outside median +- 2 sigma, point ignored outside 4 sigma."""
    o = np.argsort(t); t, m, e, ci, d = t[o], m[o], e[o], ci[o], d[o]
    n = len(m)
    es = np.sqrt((e / np.median(e)) ** 2 + (ci / np.median(ci)) ** 2 + (d / max(np.median(d), 1e-9)) ** 2)
    dev = np.abs(es - np.median(es)); sd = es.std()
    hi2, hi4 = dev > 2 * sd, dev > 4 * sd
    minchg = max(0.05, (m.max() - m.min()) / (2 * n))
    out = []
    for i in range(n - 1):
        for j in range(i + 1, min(i + 4, n)):
            if hi4[i] or hi4[j]:
                continue
            X = X_HI if (hi2[i] or hi2[j]) else X_BASE
            dm = m[j] - m[i]
            if abs(dm) > X * (e[i] + e[j]) and abs(dm) > minchg:
                sgn = -1 if dm < 0 else 1
                if not out or out[-1] != sgn:
                    out.append(sgn)
                break
    return out


def thesis_select_v1(fl):
    """V1: as thesis_select, but a filter that only fades ([1]) also counts as a TDE-like filter."""
    use = [x for x in fl if len(x[0]) >= 8 and x[0].max() - x[0].min() > 30]
    if not use:
        return False
    sh = [thesis_shape(*x[:5]) for x in use]
    rngs = [x[1].max() - x[1].min() for x in use]
    if not any(s_ in ([-1, 1], [1]) for s_ in sh):
        return False
    for s_, x, rg in zip(sh, use, rngs):
        if s_ in ([-1, 1], [-1], [1], []):
            continue
        if x[5] or rg > max(rngs) / 5:
            return False
    return True


# ---- V2/V3: joint flare-vs-constant template fit -----------------------------------------------------
TAU = np.array([30., 60., 120., 250., 500.])     # observer-frame exponential decline (d)
SIG = np.array([15., 40.])                        # observer-frame Gaussian rise sigma (d)


def templates(t, t_lo, t_hi):
    t0 = np.linspace(t_lo, t_hi, 80)
    T0, TA, SG = [a.ravel() for a in np.meshgrid(t0, TAU, SIG, indexing="ij")]
    dt = t[None, :] - T0[:, None]
    return np.where(dt < 0, np.exp(-0.5 * (dt / SG[:, None]) ** 2), np.exp(-dt / TA[:, None]))


def flare_fit(curves_k, t_lo, t_hi):
    """curves_k: list of (t, m (k,n), e (k,n)). For every MC row: max over templates (common t0, rise, decline for
    all filters; free baseline and amplitude per filter, amplitude > 0 = brightening) of
    dchi2 = chi2(constant) - chi2(flare), and the reduced chi2 of the best flare model."""
    dsum = None; c0 = 0; npts = 0
    for t, m, e in curves_k:
        f = 10 ** (-0.4 * (m - 25)); sf = f * e / 1.0857; w = 1 / sf ** 2
        Tm = templates(t, t_lo, t_hi)                                  # (ntemp, n)
        S = w.sum(1, keepdims=True); Sy = (w * f).sum(1, keepdims=True); Syy = (w * f * f).sum(1)
        Sx = w @ Tm.T; Sxx = w @ (Tm ** 2).T; Sxy = (w * f) @ Tm.T
        cov = Sxy - Sx * Sy / S; var = np.maximum(Sxx - Sx ** 2 / S, 1e-30)
        d = np.where(cov > 0, cov ** 2 / var, 0.0)
        dsum = d if dsum is None else dsum + d
        c0 = c0 + Syy - Sy[:, 0] ** 2 / S[:, 0]; npts += len(t)
    dm = dsum.max(1)
    dof = max(npts - 2 * len(curves_k) - 3, 1)
    return dm, (c0 - dm) / dof


def flare_fit_robust(curves_k, t_lo, t_hi):
    """curves_k: list of (t, m (k,n), sigma_peer). Errors = scatter of non-variable peers (1.4826 x their median MAD,
    same field/filter/0.5-mag bin; the HCV noise model). The single most deviant bright point of each MC row is
    given zero weight before the fit. Returns dchi2 (robust), reduced chi2 of the best flare, and the number of points
    >= 3 sigma brighter than the filter median (before the drop)."""
    fs, ws, zs = [], [], []
    for t, m, sp in curves_k:
        f = 10 ** (-0.4 * (m - 25))
        med = np.median(f, 1, keepdims=True)
        sf = med * sp / 1.0857                          # peer scatter in flux at the median level
        fs.append(f); ws.append(np.broadcast_to(1 / sf ** 2, f.shape).copy()); zs.append((f - med) / sf)
    zall = np.concatenate(zs, 1)
    nsup = (zall >= 3).sum(1)
    j = zall.argmax(1)
    off = 0
    for q, zf in enumerate(zs):
        n = zf.shape[1]
        hit = (j >= off) & (j < off + n)
        ws[q][np.flatnonzero(hit), (j[hit] - off)] = 0.0
        off += n
    dsum = None; c0 = 0; npts = 0
    for (t, m, sp), f, w in zip(curves_k, fs, ws):
        Tm = templates(t, t_lo, t_hi)
        S = w.sum(1, keepdims=True); Sy = (w * f).sum(1, keepdims=True); Syy = (w * f * f).sum(1)
        Sx = w @ Tm.T; Sxx = w @ (Tm ** 2).T; Sxy = (w * f) @ Tm.T
        cov = Sxy - Sx * Sy / S; var = np.maximum(Sxx - Sx ** 2 / S, 1e-30)
        d = np.where(cov > 0, cov ** 2 / var, 0.0)
        dsum = d if dsum is None else dsum + d
        c0 = c0 + Syy - Sy[:, 0] ** 2 / S[:, 0]; npts += len(t) - 1
    dm = dsum.max(1)
    return dm, (c0 - dm) / max(npts - 2 * len(curves_k) - 3, 1), nsup


def thesis_select(fl):
    """Sec. 4.4. fl: list of (t, mag, err, CI, D, hcv_variable) per filter. Only light curves with >= 8 points and
    a > 30-day baseline are used. Needs one filter with shape [-1, 1]; any filter with a shape other than [-1, 1],
    [-1], [1], [] excludes the source if HCV-variable, or if its range is > 1/5 of the largest range.
    Returns (passes pre-filters, has a [-1, 1] filter, selected)."""
    use = [x for x in fl if len(x[0]) >= 8 and x[0].max() - x[0].min() > 30]
    if not use:
        return False, False, False
    sh = [thesis_shape(*x[:5]) for x in use]
    rngs = [x[1].max() - x[1].min() for x in use]
    if not any(s_ == [-1, 1] for s_ in sh):
        return True, False, False
    for s_, x, rg in zip(sh, use, rngs):
        if s_ in ([-1, 1], [-1], [1], []):
            continue
        if x[5] or rg > max(rngs) / 5:
            return True, True, False
    return True, True, True


Lg = L[L.MatchID.isin(gal.index)]
MC = []
rows = []
ZS = [3.0, 3.6, 5.0]
for mid, gl in Lg.groupby("MatchID"):
    gi = gal.loc[mid]
    z = gi.z_best
    dl = Planck18.luminosity_distance(z).to_value("cm")
    curves = []
    for f, x in gl.groupby("Filter"):
        if f not in LAM or len(x) < 5:
            continue
        gid = key.get((mid, f))
        mb0 = np.round(x.CorrMag.mean() * 2) / 2
        if (gid, f, mb0) not in thr:
            continue
        curves.append((f, gid, x.MJD.values, x.CorrMag.values, x.MagErr.values, x.CI.values, x.D.values))
    if not curves:
        continue
    t_all = np.concatenate([c[2] for c in curves])
    t_lo, t_hi = t_all.min() - PRE_D, t_all.max()
    window = t_hi - t_lo
    # Monte Carlo TDE draws (rest-frame parameters)
    t0 = rng.uniform(t_lo, t_hi, NMC)
    logLg = np.interp(rng.uniform(0, 1, NMC), _cdf, _lg)
    k = rng.integers(0, len(Y4), NMC)             # joint draw of a real ZTF TDE (Yao+2023 Table 4)
    T = 10 ** Y4.logTbb.values[k]
    s_rise = Y4.t_half_rise_d.values[k] / np.sqrt(2 * np.log(2))   # Gaussian rise (van Velzen+2021 form, Karmen eq. 4)
    tau = Y4.t_half_decline_d.values[k] / np.log(2)                # exponential decline
    det = {zc: np.zeros(NMC, bool) for zc in ZS}
    nhi = np.zeros(NMC, int)
    nrej = np.zeros(NMC, int)
    store = []
    for f, gid, t, m, e, cip, dp in curves:
        lam_rest = LAM[f] / (1 + z)
        if lam_rest < 1216:
            continue
        # nu L_nu(4770) = Lg  -> L_nu(4770) = Lg * 4770e-8 / c
        Lnu_g = 10 ** logLg * 4770e-8 / 2.998e10
        Lnu = Lnu_g * bb_fnu_ratio(lam_rest, T)
        fnu_peak = Lnu * (1 + z) / (4 * np.pi * dl ** 2)          # erg/s/cm2/Hz
        fpk = fnu_peak / 3631e-23                                   # in units of 3631 Jy (AB zp)
        dt = (t[None, :] - t0[:, None]) / (1 + z)
        shape = np.where(dt < 0, np.exp(-0.5 * (dt / s_rise[:, None]) ** 2), np.exp(-dt / tau[:, None]))
        ftde = fpk[:, None] * shape * ee(f)
        fh = 10 ** (-0.4 * m)[None, :]
        ftot = fh + ftde
        mm = -2.5 * np.log10(ftot)
        ee_ = e[None, :] * fh / ftot
        keep = clean(t, mm)
        mad, chi2, nk, mmean = mad_chi2(mm, ee_, keep)
        mb = np.round(mmean * 2) / 2
        med0, sig0 = thr[(gid, f, np.round(m.mean() * 2) / 2)]
        zsc = np.array([(mad[i] - thr.get((gid, f, mb[i]), (med0, sig0))[0]) / thr.get((gid, f, mb[i]), (med0, sig0))[1]
                        for i in range(NMC)])
        for zc in ZS:
            det[zc] |= (zsc > zc) & (chi2 > 3) & (nk >= 5)
        store.append((t, mm, ee_, cip, dp, (zsc > 3.6) & (chi2 > 3) & (nk >= 5), 1.4826 * med0))
        sn = ftde / (fh * e[None, :] / 1.0857)
        nrej += (~keep & (sn >= 4)).sum(1)
        nhi += (sn >= 4).sum(1)
    sel = np.flatnonzero(nhi >= 2)
    if len(sel):
        dch, chr_ = flare_fit([(s_[0], s_[1][sel], s_[2][sel]) for s_ in store], t_lo, t_hi)
        v0 = np.zeros(len(sel), bool); v1 = np.zeros(len(sel), bool)
        if gi.CI > 1.5 and (t_all.max() - t_all.min()) > 30:
            for q, i in enumerate(sel):
                if det[3.6][i]:
                    fl = [(s_[0], s_[1][i], s_[2][i], s_[3], s_[4], bool(s_[5][i])) for s_ in store]
                    v0[q] = thesis_select(fl)[2]; v1[q] = thesis_select_v1(fl)
        dr, crr, nsu = flare_fit_robust([(s_[0], s_[1][sel], s_[6]) for s_ in store], t_lo, t_hi)
        MC.append(pd.DataFrame({"MatchID": mid, "det": det[3.6][sel], "v0": v0, "v1": v1, "dchi2": dch, "chi2red": chr_,
                                "dchi2r": dr, "chi2redr": crr, "nsup": nsu}))
    th = np.zeros(NMC, bool); th_pre = np.zeros(NMC, bool); th_shape = np.zeros(NMC, bool)
    if gi.CI > 1.5 and (t_all.max() - t_all.min()) > 30 and store:
        for i in np.flatnonzero(det[3.6]):
            res = thesis_select([(s_[0], s_[1][i], s_[2][i], s_[3], s_[4], bool(s_[5][i])) for s_ in store])
            th_pre[i], th_shape[i], th[i] = res
    r = {"MatchID": mid, "z": z, "lmass": gi.lmass, "uvj": gi.uvj, "field": gi.field, "CI": gi.CI,
         "n_filters": len(curves), "n_epochs": len(np.unique(np.round(t_all))), "window_d": window,
         "rate": rate_per_gal(gi.lmass, gi.yao_class), "rate_colour": rate_per_gal(gi.lmass, gi.yao_class, True)}
    for zc in ZS:
        r[f"p_hcv_z{zc}"] = det[zc].mean()
        r[f"p_found_z{zc}"] = (det[zc] & (nhi >= 2)).mean() * 0.8
    r["p_any_2pt_4sig"] = (nhi >= 2).mean()
    r["p_thesis_prefilter"] = th_pre.mean(); r["p_thesis_has_rise_fall"] = th_shape.mean(); r["p_thesis"] = th.mean()
    r["frac_flare_pts_rejected"] = nrej.sum() / max(nhi.sum(), 1)
    rows.append(r)
pd.concat(MC).to_csv(f"{out}_mc.csv.gz", index=False)
R = pd.DataFrame(rows)
R.to_csv(f"{out}_per_galaxy.csv", index=False)

R0 = 1.0
ctime = R.rate * R.window_d / 365.25 / (1 + R.z)                 # expected TDEs in the window (rate x rest years)
summ = {}
for zc in ZS:
    summ[f"N_in_HCV_Z{zc}"] = R0 * (ctime * R[f"p_hcv_z{zc}"]).sum()
    summ[f"N_found_Z{zc}"] = R0 * (ctime * R[f"p_found_z{zc}"]).sum()
summ["N_occurring_in_windows"] = R0 * ctime.sum()
summ["N_with_2pts_4sig_any_selection"] = R0 * (ctime * R.p_any_2pt_4sig).sum()
summ["N_found_Z3.6_CIcut"] = R0 * (ctime * R["p_found_z3.6"] * (R.CI >= 1.4)).sum()
# --- redshift evolution of the per-galaxy rate ---------------------------------------------------
# Karmen+2026: nuclear density D(z) = (1+z)^(0.9 alpha), alpha ~ U[1,2] (eq. 13); mergers
# M(z) = [1+(E-1) f_pair(z)] / [1+(E-1) f_pair(0)], E ~ U[10,100], t_enh/T_pair = 1 (eqs. 16-20),
# f_pair(z) = 0.056 (1+z)^5.910 exp(-1.814 (1+z)) (Ventou+2017, their eq. 17). Averaged over the priors.
al = np.linspace(1, 2, 21)[:, None]
Ee = np.linspace(10, 100, 21)[:, None]
fp = lambda zz: 0.056 * (1 + zz) ** 5.910 * np.exp(-1.814 * (1 + zz))
zz = R.z.values[None, :]
D = ((1 + zz) ** (0.9 * al)).mean(0)
Mz = ((1 + (Ee - 1) * fp(zz)) / (1 + (Ee - 1) * fp(0.0))).mean(0)
R["evo_karmen_galaxy"] = D * Mz
R["evo_kochanek"] = (1 + R.z) ** -2.32          # BHMF-only decline: factor 5 by z = 1 (Kochanek 2016 Sec. 3.4)
for ev in ["evo_karmen_galaxy", "evo_kochanek"]:
    summ[f"N_occurring_{ev}"] = (ctime * R[ev]).sum()
    summ[f"N_in_HCV_Z3.6_{ev}"] = (ctime * R[ev] * R["p_hcv_z3.6"]).sum()
    summ[f"N_found_Z3.6_{ev}"] = (ctime * R[ev] * R["p_found_z3.6"]).sum()
ctc = R.rate_colour * R.window_d / 365.25 / (1 + R.z)
summ["N_found_Z3.6_colour_rates"] = (ctc * R["p_found_z3.6"]).sum()
summ["frac_of_4sig_flare_points_removed_by_HCV_cleaning"] = (R.frac_flare_pts_rejected * ctime).sum() / ctime.sum()
summ["n_galaxies"] = len(R)
summ["n_galaxies_rate_gt0"] = int((R.rate > 0).sum())
summ["rest_galaxy_years"] = (R.window_d / 365.25 / (1 + R.z)).sum()
pd.Series(summ).to_csv(f"{out}_summary.csv")
print(pd.Series(summ).round(4).to_string())
zb = pd.cut(R.z, [0, 0.5, 1, 1.5, 2, 3, 4])
print((R.assign(N=R0 * ctime * R["p_hcv_z3.6"], Nocc=R0 * ctime)).groupby(zb, observed=True)[["N", "Nocc"]].sum().round(4))
