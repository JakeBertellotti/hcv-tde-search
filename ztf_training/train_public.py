"""
Reproduce tdescore training (notebooks/train_tdescore.ipynb) on the public sample.

Differences from the paper, all forced by data availability:
  * sample: BTS spectroscopically-classified transients peaking after Nov 2019,
    with median distnr < 1.0 (nuclear); labels from BTS classifications
  * alerts from Fink instead of AMPEL/Kowalski
  * PS1-STRM features dropped (ZTF-internal); CatWISE from IRSA; Gaia via MAST
Training code itself is tdescore.classifier.train.train_classifier, unchanged.
"""
import os
import json
import logging
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(message)s")
for noisy in ["matplotlib", "numexpr"]:
    logging.getLogger(noisy).setLevel(logging.WARNING)

from tdescore.classifier.features import post_peak, parse_columns  # noqa: E402
from tdescore.classifier.train import train_classifier  # noqa: E402
from tdescore.combine.parse import combine_all_sources  # noqa: E402

OUT = sys.argv[1]
N_ITER = int(sys.argv[2]) if len(sys.argv) > 2 else 10

raw = pd.read_json(os.environ["TDESCORE_DATA"] + "/raw_sources.json")
raw = raw[raw["distnr"].astype(float) < 1.0].reset_index(drop=True)

df = combine_all_sources(raw, save=True)
df["class"] = df["bts_class"].astype(str).str.startswith("TDE")

# as tdescore.classifier.collate.get_all_sources: failed sncosmo fit -> worst chi2
for key in ["sncosmo_chi2pdof", "sncosmo_chisq"]:
    df[key] = pd.to_numeric(df[key], errors="coerce")
    df.loc[df[key].isna(), key] = df[key].max()

columns, descriptions = parse_columns(post_peak)
dropped = [c for c in columns if c.startswith("strm_")]
columns = [c for c in dict.fromkeys(columns) if c not in dropped]  # dedupe (color_grad twice)
missing_cols = [c for c in columns if c not in df.columns]
if missing_cols:
    raise SystemExit(f"columns missing entirely: {missing_cols}")

for c in columns:
    df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)

# parse_gaia intends "no parallax" -> 0; MAST gives NaN for 2-parameter Gaia solutions
df["gaia_aplx"] = df["gaia_aplx"].fillna(0.0)

nan_frac = df[columns].isna().mean().sort_values(ascending=False)
print("Fraction missing per feature (top 12):")
print(nan_frac.head(12).round(3).to_string())

full = df[~df[columns].isna().any(axis=1)].reset_index(drop=True)
print(f"\nNuclear sample {len(df)} ({df['class'].sum()} TDEs); "
      f"with all {len(columns)} features: {len(full)} ({full['class'].sum()} TDEs)")
print("Lost TDEs:", sorted(set(df[df['class']]['ztf_name']) - set(full[full['class']]['ztf_name'])))
full.to_csv(f"{OUT}/training_table.csv", index=False)

res, clfs = train_classifier(
    train_sources=full,
    n_iter=N_ITER,
    columns=columns,
    n_estimator_set=[75.0, 100.0, 125.0, 150.0, 175.0],
)

best = res["precision_recall_area"].idxmax()
row = res.iloc[best]
summary = {k: float(row[k]) for k in
           ["n_estimator", "score", "balanced_score", "recall", "precision",
            "roc_area", "precision_recall_area"]}
summary.update({"n_sources": int(len(full)), "n_tde": int(full["class"].sum()),
                "n_features": len(columns), "dropped_features": dropped,
                "n_iter": N_ITER})
print("\nBEST:", json.dumps(summary, indent=1))

clf = clfs[row["n_estimator"]]
joblib.dump({"model": clf, "columns": columns}, f"{OUT}/tdescore_public.pkl")
res.drop(columns=["all_res"]).to_csv(f"{OUT}/metrics_by_n_estimator.csv", index=False)
row["all_res"].to_csv(f"{OUT}/cv_probabilities.csv")
imp = pd.DataFrame({"feature": columns, "importance": clf.feature_importances_})
imp.sort_values("importance", ascending=False).to_csv(f"{OUT}/feature_importance.csv", index=False)
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)
