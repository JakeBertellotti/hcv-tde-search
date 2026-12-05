"""Shared injection helpers: put Swift light curves into HSC photometry (see inject.py)."""
import sys
import warnings
import extinction
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from physics import HST_PIVOT, lum_dist_cm  # noqa: E402
from score_hubble_uv import SFD, load_detections, score_object  # noqa: E402
UVOT_WAVE = {"UVW2": 2030., "UVM2": 2231., "UVW1": 2634., "U": 3501., "B": 4329., "V": 5402.}
FEATS = ["logT_peak", "logL_peak", "dlogL_dt", "dlogT_dt", "log_wave_rest_peak"]
KW = {"n_estimators": 100, "subsample": 0.7, "eval_metric": "aucpr"}


class Source:
    def __init__(self, g):
        self.z = g["z"].iloc[0]
        dl2 = 4 * np.pi * lum_dist_cm(self.z) ** 2
        g = g[g["flux_ujy"] > 0]
        t0 = g["mjd"].min()
        self.bands = {}
        for b, h in g.groupby("band"):
            if len(h) >= 2:
                h = h.sort_values("mjd")
                self.bands[b] = (((h["mjd"] - t0) / (1 + self.z)).to_numpy(),
                                 np.log10(dl2 * h["flux_ujy"].to_numpy() * 1e-29 / (1 + self.z)),
                                 np.log10(UVOT_WAVE[b] / (1 + self.z)))
        # peak: night with highest mean log L across bands
        night = g.assign(t=(g["mjd"] - t0) / (1 + self.z), l=np.log10(g["flux_ujy"]))
        self.t_peak = night.groupby(np.floor(night["t"]))["l"].mean().idxmax()

    def lnu(self, t_rest, lam_rest):
        """Rest-frame L_nu (erg/s/Hz) at rest time t_rest, rest wavelength lam_rest (extrapolated <= 0.6 dex)."""
        pts = [(lw, np.interp(t_rest, t, l)) for t, l, lw in self.bands.values() if t[0] <= t_rest <= t[-1]]
        if len(pts) < 2:
            return 0.0
        pts.sort()
        lw, l = np.array(pts).T
        x = np.log10(lam_rest)
        if lw[0] <= x <= lw[-1]:
            return 10 ** np.interp(x, lw, l)
        # Outside the measured range: extend with the end slope (log L_nu vs log lambda),
        # up to 0.6 dex (factor 4) in wavelength. Red end slope limited to [-2.5, 1]
        # (between Rayleigh-Jeans and a cool, red SED); blue end to [-3, 6].
        if x > lw[-1] and x - lw[-1] <= 0.6:
            slope = np.clip((l[-1] - l[-2]) / (lw[-1] - lw[-2]), -2.5, 1.0)
            return 10 ** (l[-1] + slope * (x - lw[-1]))
        if x < lw[0] and lw[0] - x <= 0.6:
            slope = np.clip((l[1] - l[0]) / (lw[1] - lw[0]), -3.0, 6.0)
            return 10 ** (l[0] + slope * (x - lw[0]))
        return 0.0


def true_peak(src, z):
    """Blackbody fit to the source's own peak SED in the 2000-4400 A window (truth for comparison)."""
    from physics import fit_blackbody
    lam = np.array([2400., 3800.])
    l = np.array([src.lnu(src.t_peak, x) for x in lam])
    if (l <= 0).any():
        return np.nan, np.nan
    dl2 = 4 * np.pi * lum_dist_cm(z) ** 2
    return fit_blackbody(lam * (1 + z), l * (1 + z) / dl2 / 1e-29, z)


def inject(d, src, z, t_peak_obs):
    """Return a copy of the HSC detections with the source's flux added."""
    d = d.copy()
    ebv = SFD.ebv(d["MatchRA"].iloc[0], d["MatchDec"].iloc[0])
    dl2 = 4 * np.pi * lum_dist_cm(z) ** 2
    add = np.zeros(len(d))
    for i, (mjd, f) in enumerate(zip(d["StartMJD"].to_numpy(), d["Filter"].to_numpy())):
        if f not in HST_PIVOT:
            continue
        t_rest = src.t_peak + (mjd - t_peak_obs) / (1 + z)
        l_nu = src.lnu(t_rest, HST_PIVOT[f] / (1 + z))
        if l_nu > 0:
            a_mw = extinction.fitzpatrick99(np.array([float(HST_PIVOT[f])]), 3.1 * ebv)[0]
            add[i] = l_nu * (1 + z) / dl2 / 1e-29 * 10 ** (-0.4 * a_mw)
    flux = 10 ** (-0.4 * (d["MagAper2"].to_numpy() - 23.9)) + add
    d["MagAper2"] = -2.5 * np.log10(flux) + 23.9
    d.attrs["delta"] = add
    return d, add.max()


OUTLIERS = True


def quieten(d, rng):
    """Same visits/filters/host level, own flare removed: flux = median + N(0, 1.4826 MAD) per filter."""
    d = d.copy()
    f = 10 ** (-0.4 * (d["MagAper2"] - 23.9))
    for filt, idx in d.groupby(["Filter", "Detector"]).groups.items():
        base = np.median(f[idx])
        noise = 1.4826 * np.median(np.abs(f[idx] - base))
        f[idx] = base + noise * rng.standard_normal(len(idx))
        if OUTLIERS:  # occasional bad visits (+-5-15 sigma), as seen in real HSC light curves
            bad = rng.random(len(idx)) < 0.02
            f[idx[bad]] += noise * rng.choice([-1, 1], bad.sum()) * rng.uniform(5, 15, bad.sum())
    d["MagAper2"] = -2.5 * np.log10(np.clip(f, 1e-6, None)) + 23.9
    return d


def artifact_inject(d, rng):
    """A spurious single-visit spike (occasionally two visits) in one camera+filter band."""
    d = d.copy()
    f = 10 ** (-0.4 * (d["MagAper2"].to_numpy() - 23.9))
    band = (d["Filter"] + "|" + d["Detector"]).to_numpy()
    bands = [b for b in np.unique(band) if (band == b).sum() >= 3]
    b = bands[rng.integers(len(bands))]
    m = np.where(band == b)[0]
    noise = 1.4826 * np.median(np.abs(f[m] - np.median(f[m])))
    delta = np.zeros(len(f))
    days = np.unique(np.floor(d["StartMJD"].to_numpy()[m]))
    for day in rng.choice(days, min(len(days), 1 + int(rng.random() < 0.15)), replace=False):
        hit = m[np.floor(d["StartMJD"].to_numpy()[m]) == day]
        delta[hit] = noise * 10 ** rng.uniform(np.log10(4), np.log10(40))
    f = f + delta
    d["MagAper2"] = -2.5 * np.log10(np.clip(f, 1e-6, None)) + 23.9
    d.attrs["delta"] = delta
    return d


def holdout_model(train, name):
    t = train[train["name"] != name]
    xr, yr = RandomOverSampler(sampling_strategy=0.5, random_state=0).fit_resample(
        t[FEATS].to_numpy(float), t["class"].to_numpy(int))
    return {"model": XGBClassifier(**KW).fit(xr, yr), "features": FEATS}


def agn_params(rng):
    """Damped-random-walk AGN (MacLeod et al. 2010): SF_inf at 4000 A rest, tau (rest days),
    and the AGN's share of the aperture flux."""
    return {"sf0": 10 ** rng.normal(np.log10(0.25), 0.25),
            "tau": 10 ** rng.normal(np.log10(200.), 0.35),
            "f_agn": 10 ** rng.uniform(np.log10(0.05), 0.0)}


def agn_inject(d, p, z, rng):
    """Add DRW variability of an AGN contributing f_agn of each filter's median flux."""
    d = d.copy()
    f = 10 ** (-0.4 * (d["MagAper2"].to_numpy() - 23.9))
    t = d["StartMJD"].to_numpy()
    order = np.argsort(t)
    x = np.empty(len(t))
    prev = None
    for i in order:  # exact Ornstein-Uhlenbeck update in rest-frame time, unit variance
        if prev is None:
            x[i] = rng.standard_normal()
        else:
            a = np.exp(-(t[i] - t[prev]) / (1 + z) / p["tau"])
            x[i] = a * x[prev] + np.sqrt(1 - a * a) * rng.standard_normal()
        prev = i
    filt = d["Filter"].to_numpy()
    DELTA = np.zeros(len(t))
    for flt in np.unique(filt):
        if flt not in HST_PIVOT:
            continue
        m = filt == flt
        lam_rest = HST_PIVOT[flt] / (1 + z)
        sigma = p["sf0"] * (lam_rest / 4000.) ** -0.479 / np.sqrt(2)   # mag
        f_agn = p["f_agn"] * np.median(f[m])
        delta = f_agn * (10 ** (-0.4 * sigma * x[m]) - 1)
        f[m] = f[m] + delta
        DELTA[m] = delta
    d["MagAper2"] = -2.5 * np.log10(np.clip(f, 1e-6, None)) + 23.9
    d.attrs["delta"] = DELTA
    return d


def signal_visits(d_quiet, delta):
    """Number of exposures whose injected change is >= 3x that filter's noise (quiet-host scatter)."""
    f = 10 ** (-0.4 * (d_quiet["MagAper2"].to_numpy() - 23.9))
    err = (1.21 * 0.921 * f * d_quiet["MagErr"].to_numpy()) if "MagErr" in d_quiet else None
    n = 0
    filt = (d_quiet["Filter"] + "|" + d_quiet["Detector"]).to_numpy()
    for flt in np.unique(filt):
        m = filt == flt
        noise = err[m] if err is not None else 1.4826 * np.median(np.abs(f[m] - np.median(f[m])))
        if np.all(np.asarray(noise) > 0):
            n += int(np.sum(np.abs(delta[m]) >= 3 * noise))
    return n
