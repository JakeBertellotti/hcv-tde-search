"""
Score the Hubble objects with the Swift-UV-trained models (uv_sim.py).

Same flare-epoch logic as score_hubble.py (excess over the median of all
visits, noise = 1.4826 MAD, anchor >= 3 sigma, other filters >= 2 sigma within
15 observed days, MW extinction corrected), but only filters whose rest
wavelength lies in the training window 2000-4400 A are used, exactly as in the
simulation.

Single-filter flares are reported as 'needs colour' unless --use-band is given.

usage: python score_hubble_uv.py OBJECTS.csv HSC_DETAILED.csv COLOUR.pkl BAND.pkl OUT.csv [--use-band]
"""
import sys
import warnings

import extinction
import joblib
import numpy as np
import pandas as pd
import sfdmap

warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from physics import HST_PIVOT, band_features, colour_features, peak_epoch_rest_wave  # noqa: E402

import os
ANCHOR_SIG, WINDOW = 3.0, 15.0
COLOUR_SIG = float(os.environ.get("HCV_COLOUR_SIG", 3.0))   # second-filter significance for a colour
CLIP_BASELINE = os.environ.get("HCV_CLIP", "0") == "1"      # host level from non-flaring visits only
REST_WIN = (2000., 4400.)
ERR_SCALE = 1.21  # HCV MagErr underestimate, measured on 798 constant extended sources
SFD = sfdmap.SFDMap(os.environ["TDESCORE_DATA"] + "/sfdmap/sfddata-master")

def load_detections(det_csv):
    det = pd.read_csv(det_csv)
    return det[(det["Det"] == "Y") & det["MagAper2"].notna() & (det["MagAper2"] > 0)].copy()


def visits_table(d):
    ebv = SFD.ebv(d["MatchRA"].iloc[0], d["MatchDec"].iloc[0])
    out = []
    # Each camera+filter is its own band: e.g. WFPC2 and ACS F606W differ by up to ~1 mag
    # in a fixed aperture, which would otherwise look like a flare or a dip.
    for (f, _cam), g in d.groupby(["Filter", "Detector"]):
        if f not in HST_PIVOT:
            continue
        a_mw = extinction.fitzpatrick99(np.array([float(HST_PIVOT[f])]), 3.1 * ebv)[0]
        g = g.sort_values("StartMJD")
        g = g.assign(flux=10 ** (-0.4 * (g["MagAper2"] - a_mw - 23.9)))
        has_err = "MagErr" in g and g["MagErr"].notna().all()
        if has_err:  # HCV light curves: per-exposure errors
            g = g.assign(ferr2=(0.921 * g["flux"] * g["MagErr"]) ** 2)
        v = g.groupby((g["StartMJD"].diff() > 0.5).cumsum()).agg(
            mjd=("StartMJD", "mean"), flux=("flux", "mean"),
            **({"ferr2": ("ferr2", "sum"), "nexp": ("flux", "size")} if has_err else {}))
        if len(v) < 3:
            continue
        base = np.median(v["flux"])
        if has_err:
            # catalogue errors are ~1.2x too small (calibrated on constant extended HCV sources)
            noise = ERR_SCALE * np.sqrt(v["ferr2"]) / v["nexp"]
        else:
            noise = 1.4826 * np.median(np.abs(v["flux"] - base))
        if CLIP_BASELINE:  # iterate: drop visits > 3 sigma above the host level
            for _ in range(3):
                quiet = v["flux"][v["flux"] - base < 3 * noise]
                if len(quiet) < 3:
                    break
                base = np.median(quiet)
                noise = 1.4826 * np.median(np.abs(quiet - base))
        if np.all(np.asarray(noise) > 0):
            out.append(v[["mjd", "flux"]].assign(filter=f, band=f"{f}|{_cam}", excess=v["flux"] - base,
                                                 sig=(v["flux"] - base) / noise))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


VAR_FEATURES = ["frac_pos3", "frac_neg3", "sig_skew", "n_flare_groups", "flare_span_obs",
                "peak_frac", "dip_ratio2", "eta_vn", "trend_rho", "peak_confirmed", "peak_nvis"]


def variability_features(v):
    """
    Redshift-free long-baseline behaviour (sig = excess / robust scatter per
    camera+filter band). A transient on a constant host gives one bright group
    lasting several visits, seen in more than one band, and no repeated dips;
    an AGN drifts up and down coherently for years; an artifact is one visit
    in one band.
    """
    from scipy.stats import spearmanr
    sig = v["sig"].clip(-50, 50).to_numpy()
    base = (v["flux"] - v["excess"]).to_numpy()
    frac = v["excess"].to_numpy() / base
    out = {"frac_pos3": float(np.mean(sig >= 3)), "frac_neg3": float(np.mean(sig <= -3))}
    out["sig_skew"] = float(pd.Series(sig).skew()) if len(sig) > 2 else np.nan
    t = np.sort(v.loc[v["sig"] >= 3, "mjd"].to_numpy())
    if len(t):
        groups = np.split(t, np.where(np.diff(t) > 365)[0] + 1)
        out["n_flare_groups"] = len(groups)
        out["flare_span_obs"] = float(max(g[-1] - g[0] for g in groups))
    else:
        out["n_flare_groups"], out["flare_span_obs"] = 0, 0.0
    out["peak_frac"] = float(np.log10(max(frac.max(), 1e-3)))
    # dips must repeat: second-deepest dip, so one bad exposure cannot fake AGN dimming
    fs = np.sort(frac)
    out["dip_ratio2"] = float(max(-fs[1], 0) / max(frac.max(), 1e-6)) if len(fs) > 1 else 0.0
    # correlated (red-noise) variability and long-term trends, per band with enough visits
    etas, rhos = [], []
    for _, g in v.sort_values("mjd").groupby("band"):
        x = g["sig"].clip(-50, 50).to_numpy()
        if len(x) >= 5 and np.var(x) > 0:
            etas.append(np.mean(np.diff(x) ** 2) / np.var(x))
        if len(x) >= 8:
            rhos.append(abs(spearmanr(g["mjd"], x)[0]))
    out["eta_vn"] = float(np.median(etas)) if etas else np.nan
    out["trend_rho"] = float(np.max(rhos)) if rhos else np.nan
    # the most significant visit: is it confirmed by another band, and how many visits of its band flare nearby?
    k = v["sig"].idxmax()
    pk = v.loc[k]
    other = v[(v["band"] != pk["band"]) & (np.abs(v["mjd"] - pk["mjd"]) <= 15)]
    out["peak_confirmed"] = float(other["sig"].max() >= 2) if len(other) else np.nan
    # continuous version: other-band significance relative to the peak (NaN: no other band observed)
    out["peak_other_sig"] = float(other["sig"].max()) if len(other) else np.nan
    out["peak_other_ratio"] = float(other["sig"].max() / pk["sig"]) if len(other) and pk["sig"] > 0 else np.nan
    same = v[(v["band"] == pk["band"]) & (np.abs(v["mjd"] - pk["mjd"]) <= 100) & (v["sig"] >= 2)]
    out["peak_nvis"] = int(len(same))
    return out


def score_object(d, z, colour_model, band_model, use_band=False):
    """Features + score for one object's HSC detections d at redshift z."""
    res = {}
    v = visits_table(d)
    if not v.empty:
        res.update(variability_features(v))
    if v.empty or (v["sig"] >= ANCHOR_SIG).sum() == 0 or not (z > 0):
        res["status"] = "no >=3 sigma flare epoch"
        return res
    rest = v["filter"].map(HST_PIVOT) / (1 + z)
    res["filters_in_window"] = ",".join(sorted(v.loc[rest.between(*REST_WIN), "filter"].unique()))
    v = v[rest.between(*REST_WIN)]
    anchors = v[v["sig"] >= ANCHOR_SIG].sort_values("mjd")
    if anchors.empty:
        res["status"] = "flare only outside 2000-4400 A rest: not scorable"
        return res
    epochs, used = [], set()
    for a in anchors.itertuples():
        near = v[(np.abs(v["mjd"] - a.mjd) <= WINDOW) & (v["sig"] >= COLOUR_SIG)]
        best = near.loc[near.groupby("filter")["mjd"].apply(lambda s: (s - a.mjd).abs().idxmin())]
        if best["filter"].nunique() >= 2:
            key = tuple(sorted(best.index))
            if key not in used:
                used.add(key)
                epochs.append((a.mjd, [HST_PIVOT[f] for f in best["filter"]], best["excess"].tolist()))
    res.update(colour_features(epochs, z))
    res["log_wave_rest_peak"] = peak_epoch_rest_wave(epochs, z)
    res["n_colour_epochs"] = len(epochs)
    fbest = anchors["filter"].value_counts().idxmax()
    sel = anchors[anchors["filter"] == fbest]
    res.update(band_features(sel["mjd"].to_numpy(), sel["excess"].to_numpy(), HST_PIVOT[fbest], z))
    res["band_filter"] = fbest
    if np.isfinite(res.get("logT_peak", np.nan)):
        res["status"] = "scored: colour (UV-trained)"
        res["T_at_fit_limit"] = bool(res["logT_peak"] <= np.log10(2.01e3) or res["logT_peak"] >= np.log10(9.9e4))
        X = np.array([[res[f] for f in colour_model["features"]]], float)
        res["tde_score"] = float(colour_model["model"].predict_proba(X)[0, 1])
    elif use_band:
        res["status"] = "scored: single band (UV-trained, weak)"
        X = np.array([[res[f] for f in band_model["features"]]], float)
        res["tde_score"] = float(band_model["model"].predict_proba(X)[0, 1])
    else:
        res["status"] = "needs colour: flare seen in one filter only"
    return res


def main():
    objs_csv, det_csv, colour_path, band_path, out_csv = sys.argv[1:6]
    use_band = "--use-band" in sys.argv
    objs = pd.read_csv(objs_csv)
    det = load_detections(det_csv)
    colour_model, band_model = joblib.load(colour_path), joblib.load(band_path)
    rows = []
    for o in objs.itertuples():
        d = det[det["MatchID"] == o.match_id]
        z = o.z_host
        res = {"match_id": o.match_id, "z_host": z, "known": o.known, "user_verdict": o.verdict}
        if d.empty or not np.isfinite(z) or z <= 0:
            res["status"] = "no redshift" if not np.isfinite(z) else "no data"
        else:
            res.update(score_object(d, z, colour_model, band_model, use_band))
        rows.append(res)
    out = pd.DataFrame(rows)
    out.to_csv(out_csv, index=False)
    pd.set_option("display.width", 250)
    cols = ["match_id", "z_host", "known", "status", "tde_score", "logT_peak", "logL_peak", "dlogL_dt", "dlogT_dt",
            "log_nuLnu_peak", "dlog_nuLnu_dt", "T_at_fit_limit", "filters_in_window", "user_verdict"]
    print(out[[c for c in cols if c in out]].sort_values("tde_score", ascending=False).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
