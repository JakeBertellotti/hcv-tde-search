"""
Turn Swift UVOT light curves (uv_lightcurves.py) of TDEs and SNe into
Hubble-like observations and compute the same features as for the Hubble objects.

For each realisation of a source:
  * draw a Hubble configuration: redshift (from the Hubble objects, +-15%) and
    that object's filter set; number of flare epochs from the Hubble pool
  * the source's rest-frame SED on each chosen night is interpolated in
    log L_nu vs log wavelength between its UVOT bands (2030-5400 A rest)
  * each epoch is observed in 2 random Hubble filters whose rest wavelength
    at the drawn redshift falls inside the source's measured range (+-10%)
  * fluxes moved to the drawn redshift (luminosity distance, time dilation),
    5% noise, epochs fainter than AB 26.5 in both filters are dropped
Redshift is drawn the same way for TDEs and SNe, so rest wavelength is not a
redshift (class) proxy here, apart from real detectability.

usage: python uv_sim.py UV_LC.csv OBJECTS.csv HSC_DETAILED.csv OUT.csv [N_REAL]
"""
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from physics import (HST_PIVOT, band_features, colour_features, lum_dist_cm,  # noqa: E402
                     peak_epoch_rest_wave)
from ztf_sim import HST_EPOCH_POOL  # noqa: E402

UVOT_WAVE = {"UVW2": 2030., "UVM2": 2231., "UVW1": 2634., "U": 3501., "B": 4329., "V": 5402.}
MAG_LIM, NOISE = 26.5, 0.05
# Common rest-frame window covered by every source (UVW2..V for z_src <= 0.23):
# using wavelengths only some sources reach would leak source redshift (= class).
REST_WIN = (np.log10(2000.), np.log10(4400.))

lc_csv, objs_csv, det_csv, out_csv = sys.argv[1:5]
n_real = int(sys.argv[5]) if len(sys.argv) > 5 else 20
lc = pd.read_csv(lc_csv)
objs = pd.read_csv(objs_csv)
det = pd.read_csv(det_csv)
det = det[(det["Det"] == "Y") & det["Filter"].isin(HST_PIVOT)]

# Hubble configurations: each object's filters with >= 3 visits; redshifts from objects with z
nvis = det.groupby(["MatchID", "Filter"])["StartMJD"].apply(lambda s: s.round(0).nunique())
filt_sets = [list(g.index.get_level_values(1)[g.values >= 3]) for _, g in nvis.groupby(level=0)]
filt_sets = [f for f in filt_sets if len(f) >= 2]
z_pool = objs["z_host"].dropna().to_numpy()
z_pool = z_pool[z_pool > 0]


def sed_nights(g):
    """Per night: (rest-frame days since first night, log lam_rest array, log L_nu array) with >= 2 bands."""
    z = g["z"].iloc[0]
    dl2 = 4 * np.pi * lum_dist_cm(z) ** 2
    out = []
    t0 = g["mjd"].min()
    for night, n in g.groupby("night"):
        if n["band"].nunique() < 2:
            continue
        n = n[n["flux_ujy"] > 0].sort_values("band", key=lambda b: b.map(UVOT_WAVE))
        if len(n) < 2:
            continue
        lam = np.log10(n["band"].map(UVOT_WAVE).to_numpy() / (1 + z))
        lnu = np.log10(dl2 * n["flux_ujy"].to_numpy() * 1e-29 / (1 + z))
        out.append(((n["mjd"].mean() - t0) / (1 + z), lam, lnu))
    return out


rng = np.random.default_rng(1)
rows = []
for name, g in lc.groupby("name"):
    label, zs = g["label"].iloc[0], g["z"].iloc[0]
    nights = sed_nights(g)
    if len(nights) < 2:
        continue
    for r in range(n_real):
        zt = float(rng.choice(z_pool) * rng.uniform(0.85, 1.15))
        filters = filt_sets[rng.integers(len(filt_sets))]
        dl2t = 4 * np.pi * lum_dist_cm(zt) ** 2
        n_ep = min(int(rng.choice(HST_EPOCH_POOL)), len(nights))
        chosen = sorted(rng.choice(len(nights), n_ep, replace=False))
        epochs, single = [], {}
        for i in chosen:
            t_rest, lam, lnu = nights[i]
            lo, hi = max(lam[0], REST_WIN[0]), min(lam[-1], REST_WIN[1])
            ok = [f for f in filters if lo <= np.log10(HST_PIVOT[f] / (1 + zt)) <= hi]
            if not ok:
                continue
            pick = list(rng.choice(ok, min(2, len(ok)), replace=False))
            waves, fluxes = [], []
            for f in pick:
                l_nu = 10 ** np.interp(np.log10(HST_PIVOT[f] / (1 + zt)), lam, lnu)
                flux = l_nu * (1 + zt) / dl2t / 1e-29 * (1 + NOISE * rng.standard_normal())
                if flux > 0 and -2.5 * np.log10(flux) + 23.9 < MAG_LIM:
                    waves.append(HST_PIVOT[f]); fluxes.append(flux)
                    single.setdefault(f, []).append((t_rest * (1 + zt), flux))
            if len(waves) == 2:
                epochs.append((t_rest * (1 + zt), waves, fluxes))
        if not single:
            continue  # not detectable at this redshift
        feats = {"name": name, "real": r, "label": label, "class": label == "TDE",
                 "z_src": zs, "z": zt, "filters": ",".join(filters),
                 "n_epochs": n_ep, "n_colour_epochs": len(epochs)}
        feats.update(colour_features(epochs, zt))
        feats["log_wave_rest_peak"] = peak_epoch_rest_wave(epochs, zt)
        fbest = max(single, key=lambda f: len(single[f]))
        tt, ff = np.array(single[fbest]).T
        feats.update(band_features(tt, ff, HST_PIVOT[fbest], zt))
        rows.append(feats)

df = pd.DataFrame(rows)
df.to_csv(out_csv, index=False)
obj = df.groupby("name")["class"].first()
print(f"{len(df)} realisations of {obj.size} sources ({obj.sum()} TDEs); "
      f"with colour: {df['logT_peak'].notna().mean():.0%}")
print(df.groupby("class")[["logT_peak", "logL_peak", "log_wave_rest_peak", "dlogT_dt"]].median().round(2))
