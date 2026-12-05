"""
Four-class (TDE / SN / AGN / ARTIFACT) models on injection-measured features.

Cross-validation is grouped by SOURCE (a Swift TDE/SN or one simulated AGN),
so no source is in both train and test. Classes are balanced in each training
fold by random oversampling. Reports per-injection metrics and saves a model
trained on everything.

usage: python train_multiclass.py TRAIN.csv OUTDIR name=feat1,feat2[@rows] ...
  @rows: "colour" (needs logT_peak), "any" (needs the first feature) [default]
"""
import json
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
CLASSES = ["TDE", "SN", "AGN", "ARTIFACT"]
KW = {"n_estimators": 150, "subsample": 0.7, "max_depth": 4, "learning_rate": 0.1}

train_csv, outdir = sys.argv[1], sys.argv[2]
os.makedirs(outdir, exist_ok=True)
data = pd.read_csv(train_csv)
data = data[data["n_flare_groups"].fillna(0) > 0]          # HCV-like selection: >= 1 visit at >= 3 sigma
MIN_SIGNAL = int(os.environ.get("MIN_SIGNAL", 2))
data = data[data["signal_visits"] >= MIN_SIGNAL]           # the injected source itself is visible
data["y"] = data["label"].map(lambda l: {"TDE": 0, "AGN": 2, "ARTIFACT": 3}.get(l, 1))


def run(name, feats, rows_kind):
    rows = data[data["logT_peak"].notna()] if rows_kind == "colour" else data[data[feats[0]].notna()]
    rows = rows.reset_index(drop=True)
    X, y, grp = rows[feats].to_numpy(float), rows["y"].to_numpy(), rows["name"].to_numpy()
    prob = np.zeros((len(rows), len(CLASSES)))
    for it in range(2):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=it)
        for tr, te in cv.split(X, y, grp):
            xr, yr = RandomOverSampler(random_state=it).fit_resample(X[tr], y[tr])
            prob[te] += XGBClassifier(**KW).fit(xr, yr).predict_proba(X[te]) / 2
    pred = prob.argmax(1)
    cm = confusion_matrix(y, pred, labels=list(range(len(CLASSES))), normalize="true")
    m = {"model": name, "rows": rows_kind, "n_injections": int(len(rows)),
         "n_sources": {c: int(rows.loc[y == i, "name"].nunique()) for i, c in enumerate(CLASSES)},
         "roc_tde_vs_rest": float(roc_auc_score(y == 0, prob[:, 0])),
         "roc_agn_vs_rest": float(roc_auc_score(y == 2, prob[:, 2])),
         "roc_transient_vs_agn": float(roc_auc_score(y[y < 3] != 2, 1 - prob[y < 3, 2])),
         "roc_artifact_vs_rest": float(roc_auc_score(y == 3, prob[:, 3])),
         "confusion_row_true_col_pred": {c: dict(zip(CLASSES, np.round(cm[i], 3).tolist()))
                                         for i, c in enumerate(CLASSES)}}
    xr, yr = RandomOverSampler(random_state=0).fit_resample(X, y)
    model = XGBClassifier(**KW).fit(xr, yr)
    m["importance"] = dict(sorted(zip(feats, np.round(model.feature_importances_, 3).tolist()),
                                  key=lambda kv: -kv[1]))
    joblib.dump({"model": model, "features": feats, "classes": CLASSES}, f"{outdir}/{name}_model.pkl")
    rows.assign(p_tde=prob[:, 0], p_sn=prob[:, 1], p_agn=prob[:, 2], p_artifact=prob[:, 3])[
        ["name", "label", "match_id", "p_tde", "p_sn", "p_agn", "p_artifact"]].to_csv(f"{outdir}/{name}_cv.csv", index=False)
    print(json.dumps(m, indent=1), flush=True)
    return m


out = []
for spec in sys.argv[3:]:
    nm, fs = spec.split("=")
    fs, _, kind = fs.partition("@")
    out.append(run(nm, fs.split(","), kind or "any"))
json.dump(out, open(f"{outdir}/summary.json", "w"), indent=1)
