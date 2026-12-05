"""
Variant of tdescore.classifier.train.train_classifier that keeps sources with
missing features (XGBoost handles NaN natively) instead of dropping them.

Identical to tdescore: XGBClassifier(n_estimators, eval_metric="aucpr",
subsample=0.7); StratifiedKFold with K = number of TDEs; 10 shuffled
iterations; oversampling of TDEs to 1:2 inside each training fold; model
choice by precision-recall area.
Only change: RandomOverSampler instead of SMOTE (SMOTE cannot interpolate NaN).
"""
import os
import json
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.metrics import (auc, balanced_accuracy_score, precision_recall_curve,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
from tdescore.classifier.features import post_peak, parse_columns  # noqa: E402

OUT = sys.argv[1]
N_ITER = int(sys.argv[2]) if len(sys.argv) > 2 else 10

df = pd.read_json(os.environ["TDESCORE_DATA"] + "/combined_metadata.json")
df["class"] = df["bts_class"].astype(str).str.startswith("TDE")
for key in ["sncosmo_chi2pdof", "sncosmo_chisq"]:
    df[key] = pd.to_numeric(df[key], errors="coerce")
    df.loc[df[key].isna(), key] = df[key].max()
columns = [c for c in dict.fromkeys(parse_columns(post_peak)[0]) if not c.startswith("strm_")]
for c in columns:
    df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
df["gaia_aplx"] = df["gaia_aplx"].fillna(0.0)
df["complete"] = ~df[columns].isna().any(axis=1)
df = df.reset_index(drop=True)

X = df[columns].to_numpy()
y = df["class"].to_numpy().astype(int)
n_tde = int(y.sum())
print(f"{len(df)} sources, {n_tde} TDEs ({int(df['complete'].sum())} sources / "
      f"{int((df['complete'] & df['class']).sum())} TDEs have every feature)", flush=True)


def metrics(true, prob):
    pred = prob > 0.5
    prec, rec, _ = precision_recall_curve(true, prob)
    return {
        "recall": float(pred[true == 1].mean()),
        "precision": float(true[pred].mean()) if pred.sum() else float("nan"),
        "balanced_score": float(balanced_accuracy_score(true, pred)),
        "roc_area": float(roc_auc_score(true, prob)),
        "precision_recall_area": float(auc(rec, prec)),
    }


results = []
models = {}
for n_est in [75, 100, 125, 150, 175]:
    kwargs = {"n_estimators": n_est, "eval_metric": "aucpr", "subsample": 0.7}
    probs = np.full((N_ITER, len(df)), np.nan)
    for it in range(N_ITER):
        kfold = StratifiedKFold(n_tde, shuffle=True, random_state=it)
        for train, test in kfold.split(X, y):
            xt, yt = RandomOverSampler(sampling_strategy=0.5, random_state=it).fit_resample(X[train], y[train])
            probs[it, test] = XGBClassifier(**kwargs).fit(xt, yt).predict_proba(X[test])[:, 1]
    true_all = np.tile(y, N_ITER)
    m = metrics(true_all, probs.ravel())
    comp = np.tile(df["complete"].to_numpy(), N_ITER)
    m_sub = metrics(true_all[comp], probs.ravel()[comp])
    m.update({f"complete_only_{k}": v for k, v in m_sub.items()})
    m["n_estimator"] = n_est
    results.append(m)
    xr, yr = RandomOverSampler(sampling_strategy=0.5, random_state=0).fit_resample(X, y)
    models[n_est] = XGBClassifier(**kwargs).fit(xr, yr)
    df[f"prob_{n_est}"] = probs.mean(axis=0)
    print(n_est, json.dumps({k: round(v, 3) for k, v in m.items()}), flush=True)

res = pd.DataFrame(results)
best = res.loc[res["precision_recall_area"].idxmax()]
n_best = int(best["n_estimator"])
summary = best.to_dict()
summary.update({"n_sources": len(df), "n_tde": n_tde, "n_features": len(columns), "n_iter": N_ITER})
print("BEST", json.dumps(summary, indent=1))

res.to_csv(f"{OUT}/metrics_by_n_estimator.csv", index=False)
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)
df[["ztf_name", "bts_class", "class", "complete", f"prob_{n_best}"]].rename(
    columns={f"prob_{n_best}": "cv_mean_prob"}).to_csv(f"{OUT}/cv_probabilities.csv", index=False)
joblib.dump({"model": models[n_best], "columns": columns}, f"{OUT}/tdescore_public_missing.pkl")
pd.DataFrame({"feature": columns, "importance": models[n_best].feature_importances_}).sort_values(
    "importance", ascending=False).to_csv(f"{OUT}/feature_importance.csv", index=False)
