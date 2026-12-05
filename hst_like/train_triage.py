"""
Triage model on HCV light curves: TRANSIENT (injected Swift TDEs + SNe in real
constant galaxies) vs AGN (real) vs ARTIFACT (real, HCV expert flag).

Cross-validated with folds grouped by source (a Swift source or a real HCV
object), classes balanced by oversampling in each training fold. Real HCV
supernovae are never trained on and are scored as an independent test.

usage: python train_triage.py FEATS.csv OUTDIR [feat1,feat2,...]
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
CLASSES = ["TRANSIENT", "AGN", "ARTIFACT"]
FEATS = ["frac_pos3", "frac_neg3", "sig_skew", "n_flare_groups", "flare_span_obs", "peak_frac",
         "dip_ratio2", "eta_vn", "trend_rho", "peak_confirmed", "peak_nvis",
         "frac_pos5", "log_chi2", "log_max_sig", "peak_other_sig", "peak_other_ratio"]
KW = {"n_estimators": 200, "subsample": 0.7, "max_depth": 4, "learning_rate": 0.05}

feats_csv, outdir = sys.argv[1], sys.argv[2]
feats = sys.argv[3].split(",") if len(sys.argv) > 3 else FEATS
os.makedirs(outdir, exist_ok=True)
df = pd.read_csv(feats_csv)
df["cls"] = df["label"].replace({"TDE": "TRANSIENT", "SN": "TRANSIENT"})
train = df[df["cls"].isin(CLASSES)].reset_index(drop=True)
X, y, g = train[feats].to_numpy(float), train["cls"].map(CLASSES.index).to_numpy(), train["name"].to_numpy()

prob = np.zeros((len(train), 3))
for it in range(3):
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=it).split(X, y, g):
        xr, yr = RandomOverSampler(random_state=it).fit_resample(X[tr], y[tr])
        prob[te] += XGBClassifier(**KW).fit(xr, yr).predict_proba(X[te]) / 3
train[["p_transient", "p_agn", "p_artifact"]] = prob

# per source: average over a source's injections
per = train.groupby("name").agg(cls=("cls", "first"), label=("label", "first"),
                                p_transient=("p_transient", "mean"), p_agn=("p_agn", "mean"),
                                p_artifact=("p_artifact", "mean"))
P = per[["p_transient", "p_agn", "p_artifact"]].to_numpy()
yt = per["cls"].map(CLASSES.index).to_numpy()
cm = pd.DataFrame(confusion_matrix(yt, P.argmax(1), labels=[0, 1, 2]), index=CLASSES, columns=CLASSES)

xr, yr = RandomOverSampler(random_state=0).fit_resample(X, y)
model = XGBClassifier(**KW).fit(xr, yr)
joblib.dump({"model": model, "features": feats, "classes": CLASSES}, f"{outdir}/triage_model.pkl")

test = df[df["label"].isin(["SN_REAL", "USER"])].copy()
test[["p_transient", "p_agn", "p_artifact"]] = model.predict_proba(test[feats].to_numpy(float))
test["pred"] = np.array(CLASSES)[test[["p_transient", "p_agn", "p_artifact"]].to_numpy().argmax(1)]
sn = test[test["label"] == "SN_REAL"]

summary = {
    "features": feats,
    "cv_per_source_confusion_rows_true": cm.to_dict(orient="index"),
    "cv_roc": {c: float(roc_auc_score(yt == i, P[:, i])) for i, c in enumerate(CLASSES)},
    "cv_per_source_accuracy": float((P.argmax(1) == yt).mean()),
    "cv_per_source_balanced_accuracy": float(np.mean([(P.argmax(1)[yt == i] == i).mean() for i in range(3)])),
    "real_SNe_heldout": {"n": int(len(sn)), "pred_counts": sn["pred"].value_counts().to_dict(),
                         "median_p_transient": float(sn["p_transient"].median())},
    "importance": dict(sorted(zip(feats, np.round(model.feature_importances_, 3).tolist()), key=lambda kv: -kv[1])),
}
json.dump(summary, open(f"{outdir}/summary.json", "w"), indent=1)
per.to_csv(f"{outdir}/cv_per_source.csv")
test.to_csv(f"{outdir}/scored_real_sne_and_user.csv", index=False)
print(cm.to_string())
print(json.dumps({k: v for k, v in summary.items() if k != "cv_per_source_confusion_rows_true"}, indent=1))
