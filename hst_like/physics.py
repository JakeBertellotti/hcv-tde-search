"""
Shared physics for the HST-like TDE model: the SAME functions are used for
degraded ZTF training light curves and for Hubble light curves, so features
are defined identically on both sides.

Units: flux densities in microJansky, wavelengths in Angstrom (observed frame
unless named *_rest), times in days.
"""
import numpy as np
from astropy.cosmology import Planck18
from scipy.optimize import brentq, least_squares

H = 6.62607015e-27     # erg s
K_B = 1.380649e-16     # erg / K
C_ANG = 2.99792458e18  # Angstrom / s
SIGMA_SB = 5.670374419e-5
UJY = 1e-29            # erg/s/cm^2/Hz per microJansky

T_MIN, T_MAX = 2.0e3, 1.0e5

# Effective / pivot wavelengths (Angstrom)
ZTF_WAVE = {1: 4746.48, 2: 6366.38}  # ZTF g, r
HST_PIVOT = {
    "F098M": 9864, "F105W": 10552, "F110W": 11534, "F125W": 12486, "F139M": 13838,
    "F140W": 13923, "F160W": 15369, "F275W": 2710, "F336W": 3355, "F390W": 3924,
    "F435W": 4330, "F450W": 4557, "F475W": 4747, "F555W": 5361, "F606W": 5921,
    "F625W": 6311, "F763M": 7614, "F775W": 7692, "F814W": 8057, "F845M": 8436,
    "F850LP": 9033,
}


def planck_nu(nu, temp):
    """B_nu(T) in erg/s/cm^2/Hz/sr."""
    x = H * nu / (K_B * temp)
    return 2 * H * nu**3 / C_ANG**2 * 1e16 / np.expm1(np.clip(x, 1e-8, 700))


def lum_dist_cm(z):
    return Planck18.luminosity_distance(z).to("cm").value


def rest_lnu(flux_ujy, z):
    """Rest-frame L_nu (erg/s/Hz) at nu_rest = nu_obs (1+z)."""
    return 4 * np.pi * lum_dist_cm(z) ** 2 * np.asarray(flux_ujy) * UJY / (1 + z)


def fit_blackbody(wave_obs, flux_ujy, z):
    """
    Fit a blackbody to >= 2 positive fluxes at one epoch.
    Returns (log10 T [K], log10 L_bb [erg/s]); T is clipped to [2e3, 1e5] K.
    """
    wave_obs = np.asarray(wave_obs, float)
    flux = np.asarray(flux_ujy, float)
    ok = flux > 0
    wave_obs, flux = wave_obs[ok], flux[ok]
    if len(np.unique(wave_obs)) < 2:
        return np.nan, np.nan
    nu_rest = C_ANG / wave_obs * (1 + z)
    lnu = rest_lnu(flux, z)

    if len(wave_obs) == 2:
        # exact solution from the flux ratio
        i, j = np.argsort(nu_rest)
        target = np.log(lnu[j] / lnu[i])

        def f(log_t):
            t = 10 ** log_t
            return np.log(planck_nu(nu_rest[j], t) / planck_nu(nu_rest[i], t)) - target

        lo, hi = np.log10(T_MIN), np.log10(T_MAX)
        if f(lo) * f(hi) > 0:
            log_t = lo if abs(f(lo)) < abs(f(hi)) else hi
        else:
            log_t = brentq(f, lo, hi)
    else:
        def resid(p):
            log_t, log_s = p
            model = 10 ** log_s * planck_nu(nu_rest, 10 ** log_t)
            return np.log(model) - np.log(lnu)

        best = None
        for start in [3.8, 4.2, 4.6]:
            s0 = np.log10(np.median(lnu / planck_nu(nu_rest, 10**start)))
            r = least_squares(resid, [start, s0],
                              bounds=([np.log10(T_MIN), -np.inf], [np.log10(T_MAX), np.inf]))
            if best is None or r.cost < best.cost:
                best = r
        log_t = best.x[0]

    t = 10 ** log_t
    # L_nu = 4 pi^2 R^2 B_nu(T)  ->  L = 4 pi R^2 sigma T^4
    r2 = np.median(lnu / (4 * np.pi**2 * planck_nu(nu_rest, t)))
    return log_t, np.log10(4 * np.pi * r2 * SIGMA_SB * t**4)


def nu_lnu(flux_ujy, wave_obs, z):
    """log10 nu L_nu (erg/s) at the rest-frame frequency of the band."""
    nu_rest = C_ANG / wave_obs * (1 + z)
    return np.log10(nu_rest * rest_lnu(flux_ujy, z))


COLOUR_FEATURES = ["logT_peak", "logL_peak", "dlogL_dt", "dlogT_dt", "dt_rest_span"]
BAND_FEATURES = ["log_nuLnu_peak", "log_wave_rest", "dlog_nuLnu_dt", "dt_rest_span_band"]


def colour_features(epochs, z):
    """
    epochs: list of (time_obs, [wave_obs...], [flux_ujy...]) with >= 2 bands each.
    Returns dict of COLOUR_FEATURES (rates per 100 rest-frame days).
    """
    fits = []
    for t, waves, fluxes in epochs:
        log_t, log_l = fit_blackbody(waves, fluxes, z)
        if np.isfinite(log_l):
            fits.append((t, log_t, log_l))
    out = dict.fromkeys(COLOUR_FEATURES, np.nan)
    if not fits:
        return out
    fits.sort()
    k = int(np.argmax([f[2] for f in fits]))
    out["logT_peak"], out["logL_peak"] = fits[k][1], fits[k][2]
    if len(fits) >= 2:
        # from the brightest epoch to the last one after it (or first->last)
        a, b = (fits[k], fits[-1]) if k < len(fits) - 1 else (fits[0], fits[-1])
        dt = (b[0] - a[0]) / (1 + z)
        if dt > 0:
            out["dlogL_dt"] = 100 * (b[2] - a[2]) / dt
            out["dlogT_dt"] = 100 * (b[1] - a[1]) / dt
            out["dt_rest_span"] = dt
    return out


def band_features(times, fluxes, wave_obs, z):
    """Single band: peak nuLnu, rest wavelength, fade rate after peak (per 100 rest d)."""
    times, fluxes = np.asarray(times, float), np.asarray(fluxes, float)
    ok = fluxes > 0
    times, fluxes = times[ok], fluxes[ok]
    out = dict.fromkeys(BAND_FEATURES, np.nan)
    if len(times) == 0:
        return out
    order = np.argsort(times)
    times, fluxes = times[order], fluxes[order]
    lum = nu_lnu(fluxes, wave_obs, z)
    k = int(np.argmax(lum))
    out["log_nuLnu_peak"] = lum[k]
    out["log_wave_rest"] = np.log10(wave_obs / (1 + z))
    if len(times) >= 2:
        a, b = (k, len(times) - 1) if k < len(times) - 1 else (0, len(times) - 1)
        dt = (times[b] - times[a]) / (1 + z)
        if dt > 0:
            out["dlog_nuLnu_dt"] = 100 * (lum[b] - lum[a]) / dt
            out["dt_rest_span_band"] = dt
    return out


def peak_epoch_rest_wave(epochs, z):
    """log10 mean rest-frame wavelength of the filters at the most luminous colour epoch."""
    best, best_l = np.nan, -np.inf
    for t, waves, fluxes in epochs:
        _, log_l = fit_blackbody(waves, fluxes, z)
        if np.isfinite(log_l) and log_l > best_l:
            best_l, best = log_l, np.log10(np.mean(np.asarray(waves, float)) / (1 + z))
    return best
