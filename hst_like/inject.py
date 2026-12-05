"""
Injection-recovery test: add real Swift TDE / SN light curves to the real HSC
photometry of each Hubble object (its own visits, filters, host and noise),
then run the unchanged Hubble scoring (score_hubble_uv.score_object).

Each injected source is scored by a colour model retrained WITHOUT that source.

The source's rest-frame SED is interpolated in time (per UVOT band, log flux)
and wavelength (log L_nu vs log lambda); zero outside its measured range.
Peak placed at a random visit of the object +-20 rest days.

usage: python inject.py UV_LC.csv UV_TRAIN.csv OBJECTS.csv HSC_DETAILED.csv OUT.csv [N_SN] [N_PLACE] [--quiet]
"""
import sys
import warnings

import extinction
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from physics import HST_PIVOT, lum_dist_cm  # noqa: E402
from score_hubble_uv import load_detections, score_object  # noqa: E402
from injection import Source, holdout_model, inject, quieten, true_peak  # noqa: E402,F401

UVOT_WAVE = {"UVW2": 2030., "UVM2": 2231., "UVW1": 2634., "U": 3501., "B": 4329., "V": 5402.}
FEATS = ["logT_peak", "logL_peak", "dlogL_dt", "dlogT_dt", "log_wave_rest_peak"]
KW = {"n_estimators": 100, "subsample": 0.7, "eval_metric": "aucpr"}

lc_csv, train_csv, objs_csv, det_csv, out_csv = sys.argv[1:6]
n_sn = int(sys.argv[6]) if len(sys.argv) > 6 else 80
n_place = int(sys.argv[7]) if len(sys.argv) > 7 else 2
QUIET = "--quiet" in sys.argv  # replace each object's own variability by flat host + its noise
rng = np.random.default_rng(7)

lc = pd.read_csv(lc_csv)
train = pd.read_csv(train_csv)
train = train[train["logT_peak"].notna()]
objs = pd.read_csv(objs_csv)
objs = objs[objs["z_host"] > 0]
det = load_detections(det_csv)

labels = lc.groupby("name")["label"].first()
tdes = list(labels[labels == "TDE"].index)
sne_all = labels[labels != "TDE"]
hot = list(sne_all[sne_all.str.contains("SLSN|IIn")].index)          # the hard confusers
rest = list(rng.choice(sne_all.drop(hot).index, max(0, n_sn - len(hot)), replace=False))
names = tdes + hot + rest

rows = []
for k, name in enumerate(names, 1):
    src = Source(lc[lc["name"] == name])
    model = holdout_model(train, name)
    for o in objs.itertuples():
        d0 = det[det["MatchID"] == o.match_id]
        if d0.empty:
            continue
        if QUIET:
            d0 = quieten(d0, rng)
        mjds = d0["StartMJD"].to_numpy()
        for p in range(n_place):
            t_peak = rng.choice(mjds) + rng.uniform(-20, 20) * (1 + o.z_host)
            d, peak_add = inject(d0, src, o.z_host, t_peak)
            res = score_object(d, o.z_host, model, None)
            res["true_logT_peak"], res["true_logL_peak"] = true_peak(src, o.z_host)
            res.update(source=name, label=labels[name], match_id=o.match_id, z=o.z_host,
                       place=p, peak_injected_ujy=peak_add)
            rows.append(res)
    print(f"{k}/{len(names)} {name}", flush=True)

out = pd.DataFrame(rows)
out.to_csv(out_csv, index=False)
