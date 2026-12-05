"""
Train + cross-validate the two HST-like models on degraded ZTF realisations.

Mirrors tdescore's training: XGBClassifier(n_estimators=100, subsample=0.7,
eval_metric="aucpr"), TDE oversampling to 1:2 in each training fold,
stratified K-fold with K = number of TDE objects, repeated N_ITER times.
Folds split by OBJECT, so no object's realisations are in both train and test.

usage: python train_hst_like.py TRAIN.csv OUTDIR [N_ITER] [name=feat1,feat2 ...]
"""
import json
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from physics import BAND_FEATURES, COLOUR_FEATURES  # noqa: E402

train_csv, outdir = sys.argv[1], sys.argv[2]
N_ITER = int(sys.argv[3]) if len(sys.argv) > 3 else 3
KW = {"n_estimators": 100, "subsample": 0.7, "eval_metric": "aucpr"}

data = pd.read_csv(train_csv)
data = data.rename(columns={"name": "ztf_name", "label": "bts_class"})  # Swift UV table
data["class"] = data["class"].astype(bool)


def metrics(y, p):
    pred = p > 0.5
    prec, rec, _ = precision_recall_curve(y, p)
    return {"recall": float(pred[y == 1].mean()),
            "precision": float(y[pred].mean()) if pred.sum() else float("nan"),
            "roc_area": float(roc_auc_score(y, p)),
            "precision_recall_area": float(auc(rec, prec))}


def run(name, rows, feats):
    rows = rows.reset_index(drop=True)
    objs = rows.groupby("ztf_name")["class"].first()
    n_tde = int(objs.sum())
    X, y = rows[feats].to_numpy(float), rows["class"].to_numpy(int)
    probs = np.full((N_ITER, len(rows)), np.nan)
    for it in range(N_ITER):
        skf = StratifiedKFold(n_tde, shuffle=True, random_state=it)
        for tr_o, te_o in skf.split(objs.index, objs.to_numpy()):
            tr = rows["ztf_name"].isin(objs.index[tr_o]).to_numpy()
            te = rows["ztf_name"].isin(objs.index[te_o]).to_numpy()
            xr, yr = RandomOverSampler(sampling_strategy=0.5, random_state=it).fit_resample(X[tr], y[tr])
            probs[it, te] = XGBClassifier(**KW).fit(xr, yr).predict_proba(X[te])[:, 1]
    m = metrics(np.tile(y, N_ITER), probs.ravel())
    # per object: mean score over its realisations
    rows["cv_prob"] = probs.mean(axis=0)
    per_obj = rows.groupby("ztf_name").agg(cls=("class", "first"), prob=("cv_prob", "mean"),
                                           bts_class=("bts_class", "first"))
    m_obj = metrics(per_obj["cls"].to_numpy(int), per_obj["prob"].to_numpy())
    xr, yr = RandomOverSampler(sampling_strategy=0.5, random_state=0).fit_resample(X, y)
    model = XGBClassifier(**KW).fit(xr, yr)
    joblib.dump({"model": model, "features": feats}, f"{outdir}/{name}_model.pkl")
    imp = pd.Series(model.feature_importances_, index=feats).sort_values(ascending=False)
    per_obj.sort_values("prob", ascending=False).to_csv(f"{outdir}/{name}_cv_per_object.csv")
    summary = {"model": name, "n_objects": int(len(objs)), "n_tde": n_tde,
               "n_realisations": int(len(rows)), "per_realisation": m, "per_object_mean": m_obj,
               "importance": imp.round(3).to_dict()}
    print(json.dumps(summary, indent=1), flush=True)
    return summary


import os  # noqa: E402
os.makedirs(outdir, exist_ok=True)
colour_rows = data[data["logT_peak"].notna()]
band_rows = data[data["log_nuLnu_peak"].notna()]
if len(sys.argv) > 4:  # optional model specs "name=feat1,feat2 ..." (rows: first feature present)
    out = []
    for spec in sys.argv[4:]:
        nm, fs = spec.split("=")
        fs = fs.split(",")
        out.append(run(nm, data[data[fs[0]].notna()], fs))
else:
    out = [run("colour", colour_rows, COLOUR_FEATURES),
           run("band", band_rows, BAND_FEATURES)]
json.dump(out, open(f"{outdir}/summary.json", "w"), indent=1)
