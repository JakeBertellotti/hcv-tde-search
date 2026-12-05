"""
Training set measured by the real Hubble pipeline: every Swift source
(uv_lightcurves.csv) is injected into "quiet" versions of each Hubble object
(real visit times, filters, host level and noise; own variability removed),
plus simulated damped-random-walk AGN (injection.agn_inject) and single-visit
artifacts (injection.artifact_inject) on the same hosts; quiet hosts include
occasional +-5-15 sigma bad visits,
and features are measured with score_hubble_uv.score_object, exactly as for
the real objects.

usage: python inject_train.py UV_LC.csv OBJECTS.csv HSC_DETAILED.csv OUT.csv [TDE_PLACE] [SN_PLACE] [NPROC]
"""
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from injection import Source, agn_inject, agn_params, artifact_inject, inject, quieten, signal_visits  # noqa: E402
from score_hubble_uv import load_detections, score_object  # noqa: E402


class _Dummy:
    def predict_proba(self, x):
        return np.zeros((len(x), 2))


DUMMY = {"model": _Dummy(), "features": ["logT_peak"]}
lc_csv, objs_csv, det_csv, out_csv = sys.argv[1:5]
tde_place = int(sys.argv[5]) if len(sys.argv) > 5 else 12
sn_place = int(sys.argv[6]) if len(sys.argv) > 6 else 2
nproc = int(sys.argv[7]) if len(sys.argv) > 7 else 4

LC = pd.read_csv(lc_csv)
OBJS = pd.read_csv(objs_csv)
OBJS = OBJS[OBJS["z_host"] > 0]
DET = load_detections(det_csv)
DET = DET[DET["MatchID"].isin(OBJS["match_id"])]


N_AGN = int(os.environ.get("N_AGN", 300))
AGN_PLACE = 2


def run_agn(args):
    name, seed = args
    rng = np.random.default_rng(10_000 + seed)
    p = agn_params(rng)
    rows = []
    for o in OBJS.itertuples():
        d0 = DET[DET["MatchID"] == o.match_id]
        if d0.empty:
            continue
        for k in range(AGN_PLACE):
            dq = quieten(d0, rng)
            d = agn_inject(dq, p, o.z_host, rng)
            res = score_object(d, o.z_host, DUMMY, None)
            res["signal_visits"] = signal_visits(dq, d.attrs["delta"])
            res.pop("tde_score", None)
            res.update(name=name, label="AGN", **{"class": False}, match_id=o.match_id,
                       z=o.z_host, place=k, peak_injected_ujy=np.nan, **{"agn_" + q: v for q, v in p.items()})
            rows.append(res)
    return rows


N_ART = int(os.environ.get("N_ART", 150))


def run_art(args):
    name, seed = args
    rng = np.random.default_rng(20_000 + seed)
    rows = []
    for o in OBJS.itertuples():
        d0 = DET[DET["MatchID"] == o.match_id]
        if d0.empty:
            continue
        for k in range(AGN_PLACE):
            dq = quieten(d0, rng)
            d = artifact_inject(dq, rng)
            res = score_object(d, o.z_host, DUMMY, None)
            res["signal_visits"] = signal_visits(dq, d.attrs["delta"])
            res.pop("tde_score", None)
            res.update(name=name, label="ARTIFACT", **{"class": False}, match_id=o.match_id,
                       z=o.z_host, place=k, peak_injected_ujy=np.nan)
            rows.append(res)
    return rows


def run(args):
    name, seed = args
    if name.startswith("AGN_"):
        return run_agn(args)
    if name.startswith("ART_"):
        return run_art(args)
    rng = np.random.default_rng(seed)
    g = LC[LC["name"] == name]
    label = g["label"].iloc[0]
    src = Source(g)
    n_place = tde_place if label == "TDE" else sn_place
    rows = []
    for o in OBJS.itertuples():
        d0 = DET[DET["MatchID"] == o.match_id]
        if d0.empty:
            continue
        mjds = d0["StartMJD"].to_numpy()
        for p in range(n_place):
            dq = quieten(d0, rng)
            t_peak = rng.choice(mjds) + rng.uniform(-20, 20) * (1 + o.z_host)
            d, peak_add = inject(dq, src, o.z_host, t_peak)
            res = score_object(d, o.z_host, DUMMY, None)
            res["signal_visits"] = signal_visits(dq, d.attrs["delta"])
            res.pop("tde_score", None)
            res.update(name=name, label=label, **{"class": label == "TDE"}, match_id=o.match_id,
                       z=o.z_host, place=p, peak_injected_ujy=peak_add)
            rows.append(res)
    return rows


if __name__ == "__main__":
    names = sorted(LC["name"].unique()) + [f"AGN_{i:03d}" for i in range(N_AGN)] + \
        [f"ART_{i:03d}" for i in range(N_ART)]
    rows = []
    with Pool(nproc) as pool:
        for i, r in enumerate(pool.imap_unordered(run, [(n, i) for i, n in enumerate(names)]), 1):
            rows += r
            if i % 50 == 0:
                print(f"{i}/{len(names)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    c = df[df["logT_peak"].notna()]
    print(f"{len(df)} injections; colour-measurable {len(c)} "
          f"({c.groupby('name')['class'].first().sum()} TDEs, {c['name'].nunique()} sources)")
