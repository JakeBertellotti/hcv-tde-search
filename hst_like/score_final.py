"""
Score the Hubble objects with the four-class (TDE / SN / AGN / ARTIFACT) models trained
on injections (train_multiclass.py), choosing per object the richest model its
data allow:
  colour_var  : 3-sigma two-filter colour in the 2000-4400 A rest window (needs z)
  band_var    : flare in one filter inside the window (needs z)
  variability : long-baseline behaviour only (no colour, no redshift needed)

usage: python score_final.py OBJECTS.csv HSC_DETAILED.csv MODELDIR OUT.csv
"""
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from score_hubble_uv import load_detections, score_object  # noqa: E402


class _Dummy:
    def predict_proba(self, x):
        return np.zeros((len(x), 2))


DUMMY = {"model": _Dummy(), "features": ["logT_peak"]}

objs_csv, det_csv, model_dir, out_csv = sys.argv[1:5]
objs = pd.read_csv(objs_csv)
det = load_detections(det_csv)
models = {m: joblib.load(f"{model_dir}/{m}_model.pkl") for m in ("colour_var", "band_var", "variability")}

rows = []
for o in objs.itertuples():
    d = det[det["MatchID"] == o.match_id]
    res = {"match_id": o.match_id, "z_host": o.z_host, "known": o.known, "user_verdict": o.verdict}
    if d.empty:
        res["model"] = "no data"
        rows.append(res)
        continue
    f = score_object(d, o.z_host, DUMMY, None)
    f.pop("tde_score", None)
    res.update(f)
    if not f.get("n_flare_groups", 0):
        res["model"] = "none: no visit at >= 3 sigma"
        rows.append(res)
        continue
    for name in ("colour_var", "band_var", "variability"):
        m = models[name]
        x = np.array([[f.get(k, np.nan) for k in m["features"]]], float)
        if name == "colour_var" and not np.isfinite(f.get("logT_peak", np.nan)):
            continue
        if name == "band_var" and not np.isfinite(f.get("log_nuLnu_peak", np.nan)):
            continue
        p = m["model"].predict_proba(x)[0]
        res.update(model=name, p_tde=p[0], p_sn=p[1], p_agn=p[2], p_artifact=p[3])
        break
    rows.append(res)

out = pd.DataFrame(rows)
P = out[["p_tde", "p_sn", "p_agn", "p_artifact"]]
out["best_class"] = np.where(P.notna().all(axis=1), P.fillna(-1).idxmax(axis=1).str[2:].str.upper(), "")
out.to_csv(out_csv, index=False)
pd.set_option("display.width", 250)
cols = ["match_id", "z_host", "known", "model", "p_tde", "p_sn", "p_agn", "p_artifact", "best_class",
        "peak_confirmed", "peak_nvis", "dip_ratio2", "eta_vn", "trend_rho", "user_verdict"]
print(out[cols].sort_values("p_tde", ascending=False).round(2).to_string(index=False))
