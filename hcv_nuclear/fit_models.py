"""
Physical model comparison on aligned nuclear difference photometry (diffphot.py output).

For each object, the per-image difference fluxes (uJy, relative to the typical level of each
camera+filter band) are fitted with five models; each has free per-band offsets c_b.

  CONST     : c_b only
  ARTIFACT  : c_b + one free spike in ONE image (the most deviant one)
  AGN       : c_b + damped random walk shared by all bands, amplitude a(lam) = a0 (lam/6000)^-p
              (Gaussian-process marginal likelihood; hyper-parameters maximised)
  TDE       : blackbody at constant T in [1.2e4, 5e4] K; luminosity Gaussian rise (5-60 d rest),
              power-law decline (t+t_d)^-5/3 with t_d in [15, 300] d rest; peak L_bb in [1e42.5, 1e45.5] erg/s
  SN        : blackbody cooling from T_pk in [6e3, 2.5e4] K with e-folding 10-80 d (floor 3500 K);
              Gaussian rise (3-25 d rest), exponential decline (8-120 d rest); peak L_bb in [1e41.5, 1e44.5]

Evidence approximation: ln Z = ln L_max - k/2 ln n (BIC); probabilities with equal model priors.
Redshift: host catalogue (3D-HST) when matched, otherwise a grid in z is profiled.

usage: python fit_models.py PHOT_DIR Z_TABLE.csv OUT.csv [NPROC]
   Z_TABLE.csv: MatchID, z (may be empty)
"""
import glob
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "hst_like"))
from physics import HST_PIVOT  # noqa: E402

from astropy.cosmology import Planck18  # noqa: E402

H, KB, C = 6.62607e-27, 1.380649e-16, 2.99792458e10
SIGMA_SB = 5.6704e-5
MIN_SIG = 5.0            # objects need one image at >= 5 sigma to be fitted at all
Z_GRID = np.array([0.15, 0.3, 0.5, 0.75, 1.0, 1.4, 2.0])


def bb_fnu_ujy(lam_obs_A, T, L, z):
    """Observed f_nu (uJy) of a blackbody of temperature T (K) and bolometric luminosity L (erg/s) at z."""
    lam_rest = lam_obs_A / (1 + z) * 1e-8
    nu = C / lam_rest
    R2 = L / (4 * np.pi * SIGMA_SB * T ** 4)                       # radius^2
    Lnu = 4 * np.pi * R2 * np.pi * (2 * H * nu ** 3 / C ** 2) / np.expm1(np.minimum(H * nu / (KB * T), 700))
    dl = Planck18.luminosity_distance(z).to("cm").value
    return (1 + z) * Lnu / (4 * np.pi * dl ** 2) * 1e29


def load(path):
    d = pd.read_csv(path)
    d = d[np.isfinite(d["flux_ujy"]) & np.isfinite(d["err_ujy"]) & (d["err_ujy"] > 0)].copy()
    d["filt"] = d["band"].str.extract(r"_(F\d+\w*?)(?:_WF|_PC)?$")[0]
    d["lam"] = d["filt"].map(HST_PIVOT).astype(float)
    d = d[np.isfinite(d["lam"])]
    d["b"] = pd.factorize(d["band"])[0]
    # images whose residual is not a point source at the galaxy centre (misalignment dipole, or
    # centroid more than max(0.12", 1.5 px) from the galaxy light peak) cannot carry a nuclear flare:
    # their errors are inflated to |flux| so they count at most ~1 sigma
    sig = d["flux_ujy"] / d["err_ujy"]
    if "dipole" in d:
        lim = np.maximum(0.12, 1.5 * d["scale"])
        bad = (sig >= 3) & ((d["dipole"] > 0.25) | (d["centroid_off_arcsec"] > lim))
        d["flagged"] = bad
        d.loc[bad, "err_ujy"] = np.maximum(d.loc[bad, "err_ujy"], d.loc[bad, "flux_ujy"].abs())
    else:
        d["flagged"] = False
    return d.sort_values("mjd").reset_index(drop=True)


def chi2_offsets(y, e, b, model):
    """chi^2 after analytically fitting one offset per band."""
    r = y - model
    w = 1 / e ** 2
    c = np.bincount(b, w * r) / np.bincount(b, w)
    return np.sum(((r - c[b]) / e) ** 2)


def fit_const(d):
    return -0.5 * chi2_offsets(d.flux_ujy.values, d.err_ujy.values, d.b.values, 0.0), d.b.nunique()


def fit_artifact(d):
    y, e, b = d.flux_ujy.values, d.err_ujy.values, d.b.values
    best = np.inf
    for i in np.argsort(-np.abs(y / e))[:3]:
        m = np.zeros_like(y)
        m[i] = y[i]
        best = min(best, chi2_offsets(y, e, b, m))
    return -0.5 * best, d.b.nunique() + 1


def fit_agn(d):
    t, y, e, b = d.mjd.values, d.flux_ujy.values, d.err_ujy.values, d.b.values
    lam = d.lam.values
    nb = b.max() + 1
    X = np.zeros((len(y), nb))
    X[np.arange(len(y)), b] = 1
    dt = np.abs(t[:, None] - t[None, :])

    def nll(p):
        a0, pidx, tau = np.exp(p[0]), p[1], np.exp(p[2])
        a = a0 * (lam / 6000.) ** (-pidx)
        K = np.outer(a, a) * np.exp(-dt / tau) + np.diag(e ** 2)
        try:
            Lc = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e10
        Ki_y = np.linalg.solve(Lc.T, np.linalg.solve(Lc, y))
        Ki_X = np.linalg.solve(Lc.T, np.linalg.solve(Lc, X))
        cvec = np.linalg.lstsq(X.T @ Ki_X, X.T @ Ki_y, rcond=None)[0]   # GLS band offsets
        r = y - X @ cvec
        Ki_r = np.linalg.solve(Lc.T, np.linalg.solve(Lc, r))
        return 0.5 * r @ Ki_r + np.sum(np.log(np.diag(Lc))) + 0.5 * len(y) * np.log(2 * np.pi)

    base = 0.5 * np.sum((y / e) ** 2) + np.sum(np.log(e)) + 0.5 * len(y) * np.log(2 * np.pi)
    best = None
    amp0 = np.log(max(np.std(y), 1e-4))
    for tau0 in (30., 300., 2000.):
        for p0 in (0.0, 1.5):
            r = minimize(nll, [amp0, p0, np.log(tau0)], method="L-BFGS-B",
                         bounds=[(amp0 - 8, amp0 + 3), (-2, 4), (np.log(5), np.log(1e4))])
            if best is None or r.fun < best.fun:
                best = r
    # convert to a chi^2-like log-likelihood comparable with the other models (same Gaussian normalisation)
    lnL = -best.fun + base - 0.5 * np.sum((y / e) ** 2)
    return lnL, nb + 3, dict(agn_amp=float(np.exp(best.x[0])), agn_pidx=float(best.x[1]), agn_tau=float(np.exp(best.x[2])))


def transient_lc(t, tp, s_rise, decline, kind, z):
    """Normalised (peak = 1) bolometric light curve vs observed time."""
    x = (t - tp) / (1 + z)                       # rest-frame days from peak
    out = np.exp(-0.5 * (np.minimum(x, 0) / s_rise) ** 2)
    if kind == "TDE":
        dec = ((np.maximum(x, 0) + decline) / decline) ** (-5. / 3.)
    else:
        dec = np.exp(-np.maximum(x, 0) / decline)
    return np.where(x < 0, out, dec)


def fit_transient(d, kind, z):
    t, y, e, b, lam = d.mjd.values, d.flux_ujy.values, d.err_ujy.values, d.b.values, d.lam.values
    if kind == "TDE":
        # p = [tp, log s_rise, log t_d, log T, log L]
        bounds = [None, (np.log(5), np.log(60)), (np.log(15), np.log(300)), (np.log10(1.2e4), np.log10(5e4)), (42.5, 45.5)]
    else:
        # p = [tp, log s_rise, log tau_dec, log T_pk, log L, log tau_T]
        bounds = [None, (np.log(3), np.log(25)), (np.log(8), np.log(120)), (np.log10(6e3), np.log10(2.5e4)), (41.5, 44.5),
                  (np.log(10), np.log(80))]

    def model(p):
        lc = transient_lc(t, p[0], np.exp(p[1]), np.exp(p[2]), kind, z)
        if kind == "TDE":
            T = np.full_like(t, 10 ** p[3])
        else:
            x = np.maximum((t - p[0]) / (1 + z), 0)
            T = np.maximum(10 ** p[3] * np.exp(-x / np.exp(p[5])), 3500.)
        # luminosity scales with lc; temperature sets the colour
        return bb_fnu_ujy(lam, T, 10 ** p[4] * lc, z)

    def f(p):
        if not np.isfinite(p).all():
            return 1e12
        return 0.5 * chi2_offsets(y, e, b, model(p))

    sig = y / e
    starts = t[np.argsort(-sig)[:3]]
    best = None
    rng = np.random.default_rng(0)
    for t0 in starts:
        for dtp in (-10, 10):
            tp = t0 + dtp * (1 + z)
            bnds = [(tp - 120 * (1 + z), tp + 60 * (1 + z))] + bounds[1:]
            for _ in range(1):
                p0 = [tp] + [rng.uniform(lo, hi) for lo, hi in bounds[1:]]
                # start the luminosity near what reproduces the peak flux
                r = minimize(f, p0, method="L-BFGS-B", bounds=bnds)
                if best is None or r.fun < best.fun:
                    best = r
    k = d.b.nunique() + len(bounds)
    pr = dict(zip(["tp", "log_rise", "log_decline", "logT", "logL"] + (["log_tauT"] if kind == "SN" else []), best.x))
    return -best.fun, k, pr


def fit_object(args):
    path, z_known = args
    mid = int(os.path.basename(path)[:-4])
    try:
        d = load(path)
    except Exception as ex:  # noqa
        return dict(MatchID=mid, status=f"load error {ex}")
    res = dict(MatchID=mid, n=len(d), n_bands=d.b.nunique(), n_flagged=int(d["flagged"].sum()),
               gal_recentre_arcsec=float(d["gal_recentre_arcsec"].median()) if "gal_recentre_arcsec" in d else np.nan, max_sig=float((d.flux_ujy / d.err_ujy).max()) if len(d) else np.nan,
               n_ge5=int((d.flux_ujy / d.err_ujy >= 5).sum()) if len(d) else 0,
               n_bands_ge3=int(d.loc[d.flux_ujy / d.err_ujy >= 3, "band"].nunique()) if len(d) else 0)
    if len(d) < 4 or res["max_sig"] < MIN_SIG:
        res["status"] = "no >=5 sigma image"
        return res
    n = len(d)
    lnZ = {}
    lnL, k = fit_const(d)
    lnZ["CONST"] = lnL - 0.5 * k * np.log(n)
    lnL, k = fit_artifact(d)
    lnZ["ARTIFACT"] = lnL - 0.5 * k * np.log(n)
    lnL, k, pa = fit_agn(d)
    lnZ["AGN"] = lnL - 0.5 * k * np.log(n)
    res.update(pa)
    zs = [z_known] if np.isfinite(z_known) and z_known > 0 else list(Z_GRID)
    for kind in ("TDE", "SN"):
        best = None
        for z in zs:
            lnL, k, pr = fit_transient(d, kind, z)
            if best is None or lnL > best[0]:
                best = (lnL, k, pr, z)
        # profiling z over a grid costs one extra parameter
        lnZ[kind] = best[0] - 0.5 * (best[1] + (len(zs) > 1)) * np.log(n)
        res.update({f"{kind.lower()}_{a}": v for a, v in best[2].items()})
        res[f"{kind.lower()}_z"] = best[3]
    m = max(lnZ.values())
    w = {kk: np.exp(v - m) for kk, v in lnZ.items()}
    s = sum(w.values())
    for kk in lnZ:
        res[f"lnZ_{kk}"] = lnZ[kk]
        res[f"P_{kk}"] = w[kk] / s
    res["lnBF_TDE"] = lnZ["TDE"] - max(v for kk, v in lnZ.items() if kk != "TDE")
    res["best"] = max(lnZ, key=lnZ.get)
    res["z_used"] = "host" if len(zs) == 1 else "grid"
    res["status"] = "fitted"
    return res


if __name__ == "__main__":
    phot_dir, ztab, out = sys.argv[1:4]
    nproc = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    zt = pd.read_csv(ztab).set_index("MatchID")["z"] if os.path.exists(ztab) else pd.Series(dtype=float)
    files = sorted(glob.glob(f"{phot_dir}/*.csv"))
    jobs = [(f, float(zt.get(int(os.path.basename(f)[:-4]), np.nan))) for f in files]
    import json
    part = out + ".partial.jsonl"
    done = {json.loads(l)["MatchID"] for l in open(part)} if os.path.exists(part) else set()
    jobs = [j for j in jobs if int(os.path.basename(j[0])[:-4]) not in done]
    print(len(done), "already fitted;", len(jobs), "to fit", flush=True)
    with Pool(nproc) as pool, open(part, "a") as fh:
        for i, r in enumerate(pool.imap_unordered(fit_object, jobs, chunksize=1)):
            fh.write(json.dumps({k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()}) + "\n")
            fh.flush()
            if i % 50 == 0:
                print(i, flush=True)
    df = pd.read_json(part, lines=True)
    df.to_csv(out, index=False)
    print(df["status"].value_counts().to_string())
    if "best" in df:
        print(df["best"].value_counts().to_string())
