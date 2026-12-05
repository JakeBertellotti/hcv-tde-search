"""
Compute HST-like features for the Hubble objects (same physics.py functions as
training) and score them with the colour model where a two-filter epoch
exists, otherwise with the single-band fallback.

Excess flux per filter = visit flux - median over visits (host baseline);
noise = 1.4826 * MAD. A flare epoch is anchored on a visit with >= 3 sigma
excess; other filters within +-15 observed days with >= 2 sigma excess give
the colour. Fluxes corrected for Milky Way extinction (SFD + Fitzpatrick 99).

usage: python score_hubble.py OBJECTS.csv HSC_DETAILED.csv MODELDIR BANDMODEL.pkl OUT.csv
"""
import os
import sys
import warnings

import extinction
import joblib
import numpy as np
import pandas as pd
import sfdmap

warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from physics import HST_PIVOT, band_features, colour_features  # noqa: E402

ANCHOR_SIG, COLOUR_SIG, WINDOW = 3.0, 2.0, 15.0
Z_TRAIN_MAX = 0.16  # 99th percentile redshift of the ZTF training objects
SFD = sfdmap.SFDMap(os.environ["TDESCORE_DATA"] + "/sfdmap/sfddata-master")

objs_csv, det_csv, model_dir, band_model_path, out_csv = sys.argv[1:6]
objs = pd.read_csv(objs_csv)
det = pd.read_csv(det_csv)
det = det[(det["Det"] == "Y") & det["MagAper2"].notna() & (det["MagAper2"] > 0)].copy()
colour_model = joblib.load(f"{model_dir}/colour_model.pkl")
band_model = joblib.load(band_model_path)

rows = []
for o in objs.itertuples():
    d = det[det["MatchID"] == o.match_id]
    z = o.z_host
    res = {"match_id": o.match_id, "z_host": z, "known": o.known, "user_verdict": o.verdict}
    if d.empty or not np.isfinite(z) or z <= 0:
        res["status"] = "no redshift" if not np.isfinite(z) else "no data"
        rows.append(res)
        continue
    ebv = SFD.ebv(d["MatchRA"].iloc[0], d["MatchDec"].iloc[0])
    visits = []
    for f, g in d.groupby("Filter"):
        if f not in HST_PIVOT:
            continue
        a_mw = extinction.fitzpatrick99(np.array([float(HST_PIVOT[f])]), 3.1 * ebv)[0]
        g = g.sort_values("StartMJD")
        g = g.assign(flux=10 ** (-0.4 * (g["MagAper2"] - a_mw - 23.9)))
        v = g.groupby((g["StartMJD"].diff() > 0.5).cumsum()).agg(mjd=("StartMJD", "mean"), flux=("flux", "mean"))
        if len(v) < 3:
            continue
        base = np.median(v["flux"])
        noise = 1.4826 * np.median(np.abs(v["flux"] - base))
        if noise <= 0:
            continue
        v = v.assign(filter=f, excess=v["flux"] - base, sig=(v["flux"] - base) / noise)
        visits.append(v)
    if not visits:
        res["status"] = "no usable light curve"
        rows.append(res)
        continue
    v = pd.concat(visits, ignore_index=True)
    anchors = v[v["sig"] >= ANCHOR_SIG].sort_values("mjd")
    if anchors.empty:
        res["status"] = "no >=3 sigma flare epoch"
        rows.append(res)
        continue

    # colour epochs: each anchor + the closest >=2 sigma visit of every other filter
    epochs, used, colour_filters = [], set(), set()
    for a in anchors.itertuples():
        near = v[(np.abs(v["mjd"] - a.mjd) <= WINDOW) & (v["sig"] >= COLOUR_SIG)]
        best = near.loc[near.groupby("filter")["mjd"].apply(lambda s: (s - a.mjd).abs().idxmin())]
        if best["filter"].nunique() >= 2:
            key = tuple(sorted(best.index))
            if key not in used:
                used.add(key)
                epochs.append((a.mjd, [HST_PIVOT[f] for f in best["filter"]], best["excess"].tolist()))
                colour_filters.update(best["filter"])
    res.update(colour_features(epochs, z))
    res["n_colour_epochs"] = len(epochs)
    res["colour_filters"] = ",".join(sorted(colour_filters))
    if colour_filters:
        rw = [HST_PIVOT[f] / (1 + z) for f in colour_filters]
        res["colour_rest_min_A"], res["colour_rest_max_A"] = min(rw), max(rw)

    # single band: filter with most >=3 sigma visits
    fbest = anchors["filter"].value_counts().idxmax()
    sel = anchors[anchors["filter"] == fbest]
    res.update(band_features(sel["mjd"].to_numpy(), sel["excess"].to_numpy(), HST_PIVOT[fbest], z))
    res["band_filter"] = fbest
    res["rest_wave_A"] = HST_PIVOT[fbest] / (1 + z)
    res["n_flare_epochs"] = int(anchors["mjd"].round(0).nunique())

    if np.isfinite(res.get("logT_peak", np.nan)):
        X = np.array([[res[f] for f in colour_model["features"]]], float)
        res["tde_score"] = float(colour_model["model"].predict_proba(X)[0, 1])
        res["status"] = "scored: colour model"
        res["T_at_fit_limit"] = bool(res["logT_peak"] <= np.log10(2.01e3) or res["logT_peak"] >= np.log10(9.9e4))
    else:
        X = np.array([[res[f] for f in band_model["features"]]], float)
        res["tde_score"] = float(band_model["model"].predict_proba(X)[0, 1])
        res["status"] = "scored: single-band fallback (weak)"
    rows.append(res)

out = pd.DataFrame(rows)
# Domain flags: the training data (ZTF g,r at the BTS redshifts) only covers
# rest wavelengths REST_LO..REST_HI, and never has a blackbody pinned at 1e5 K
# for anything but a TDE. Scores outside this are extrapolation.
REST_LO, REST_HI = 4746.48 / (1 + Z_TRAIN_MAX), 6366.38
colour = out["status"].eq("scored: colour model")
out["in_training_domain"] = pd.Series(np.where(
    colour,
    ~out["T_at_fit_limit"].fillna(False).astype(bool)
    & (out["colour_rest_min_A"] >= 0.8 * REST_LO) & (out["colour_rest_max_A"] <= 1.25 * REST_HI),
    out["rest_wave_A"].between(0.8 * REST_LO, 1.25 * REST_HI)), dtype=object)
out.loc[~out["status"].str.startswith("scored"), "in_training_domain"] = None
out.to_csv(out_csv, index=False)
pd.set_option("display.width", 250)
cols = ["match_id", "z_host", "known", "status", "tde_score", "logT_peak", "logL_peak",
        "dlogL_dt", "dlogT_dt", "colour_filters", "colour_rest_min_A", "colour_rest_max_A", "in_training_domain", "user_verdict"]
print(out[[c for c in cols if c in out]].sort_values("tde_score", ascending=False).round(2).to_string(index=False))
