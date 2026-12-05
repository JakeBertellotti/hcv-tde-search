"""
Feature table for the real-data triage model (HCV light curves with error bars).

  AGN       : real HCV variables matched to spectroscopic Milliquas AGN
  ARTIFACT  : real HCV variables flagged "possible artifact" by the HCV experts, plus
              simulated single-visit single-band spikes in real constant galaxies
  TDE / SN  : Swift light curves (uv_lightcurves.csv) injected into REAL light curves of
              constant, extended HCV sources (galaxies), so real noise and glitches are kept
  SN_REAL   : real HCV supernovae (held out, never trained on)
  USER      : the user's objects (scored only)

Features: score_hubble_uv.variability_features (redshift-free) + chi2-type terms.

usage: python hcv_train.py UV_LC.csv HCV_DET.csv TESTSET.csv HOSTS.csv USER_OBJECTS.csv OUT.csv [TDE_N] [SN_N]
"""
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from injection import Source, artifact_inject, inject, signal_visits  # noqa: E402
from score_hubble_uv import variability_features, visits_table  # noqa: E402

lc_csv, det_csv, test_csv, hosts_csv, user_csv, out_csv = sys.argv[1:7]
TDE_N = int(sys.argv[7]) if len(sys.argv) > 7 else 120
SN_N = int(sys.argv[8]) if len(sys.argv) > 8 else 5

LC = pd.read_csv(lc_csv)
DET = pd.read_csv(det_csv)
DET = DET[DET["MagAper2"].notna() & DET["MagErr"].notna() & (DET["MagErr"] > 0)]
GROUPS = dict(tuple(DET.groupby("MatchID")))
HOSTS = pd.read_csv(hosts_csv)["match_id"].tolist()
USER = pd.read_csv(user_csv)
Z_POOL = USER["z_host"].dropna().to_numpy()
Z_POOL = Z_POOL[Z_POOL > 0]


def features(d):
    v = visits_table(d)
    if v.empty:
        return None
    f = variability_features(v)
    sig = v["sig"].clip(-100, 100)
    f["frac_pos5"] = float(np.mean(sig >= 5))
    f["log_chi2"] = float(np.log10(np.mean(sig ** 2) + 1e-3))
    f["log_max_sig"] = float(np.log10(max(sig.max(), 0.1)))
    f["n_bands"] = int(v["band"].nunique())
    f["n_visits"] = int(len(v))
    return f


def real_rows(args):
    mid, label = args
    d = GROUPS.get(mid)
    if d is None:
        return []
    f = features(d)
    return [] if f is None else [dict(f, name=f"HCV_{mid}", match_id=mid, label=label, injected=False)]


def injected_rows(args):
    name, seed = args
    rng = np.random.default_rng(seed)
    g = LC[LC["name"] == name]
    label = g["label"].iloc[0]
    label = "TDE" if label == "TDE" else "SN"
    src = Source(g)
    rows = []
    for k in range(TDE_N if label == "TDE" else SN_N):
        host = HOSTS[rng.integers(len(HOSTS))]
        d0 = GROUPS[host]
        z = float(rng.choice(Z_POOL) * rng.uniform(0.85, 1.15))
        t_peak = rng.choice(d0["StartMJD"].to_numpy()) + rng.uniform(-20, 20) * (1 + z)
        d, _ = inject(d0, src, z, t_peak)
        if signal_visits(d0, d.attrs["delta"]) < 2:
            continue  # injected source not actually visible
        f = features(d)
        if f is not None:
            rows.append(dict(f, name=name, match_id=host, label=label, injected=True, z=z))
    return rows


N_SPIKE = 800


def spike_rows(seed):
    """Single-visit, single-band spike (one kind of artifact) in a real constant galaxy."""
    rng = np.random.default_rng(50_000 + seed)
    host = HOSTS[rng.integers(len(HOSTS))]
    d = artifact_inject(GROUPS[host], rng)
    f = features(d)
    return [] if f is None else [dict(f, name=f"SPIKE_{seed}", match_id=host, label="ARTIFACT", injected=True)]


if __name__ == "__main__":
    test = pd.read_csv(test_csv)
    real = [(m, "AGN") for m in test.loc[test["label"] == "AGN", "MatchID"]]
    real += [(m, "ARTIFACT") for m in test.loc[test["label"] == "ARTIFACT", "MatchID"]]
    real += [(m, "SN_REAL") for m in test.loc[test["label"] == "SN", "MatchID"]]
    user_sn = USER.loc[USER["known"] == "SN", "match_id"]
    real += [(m, "SN_REAL") for m in user_sn if m not in set(test["MatchID"])]
    real += [(m, "USER") for m in USER["match_id"]]
    names = sorted(LC["name"].unique())
    rows = []
    with Pool(4) as pool:
        for r in pool.imap_unordered(real_rows, real, chunksize=20):
            rows += r
        for r in pool.imap_unordered(injected_rows, [(n, i) for i, n in enumerate(names)]):
            rows += r
        for r in pool.imap_unordered(spike_rows, range(N_SPIKE), chunksize=20):
            rows += r
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(df.groupby("label").agg(rows=("name", "size"), sources=("name", "nunique")).to_string())
