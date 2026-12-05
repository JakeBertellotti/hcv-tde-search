"""
Degrade ZTF nuclear-transient light curves into HST-like samplings and compute
the HST-like features (physics.py) for each.

Per object: clean ZTF detections (tdescore's own cleaning), Milky Way
extinction-corrected, averaged per night and band. For each of N_REAL
realisations:
  * number of epochs drawn from the Hubble sample's flare-epoch counts
  * that many nights drawn at random from the nights with a detection
  * colour features from chosen nights that have both g and r
  * single-band features from the band with most chosen nights

usage: python ztf_sim.py OUT.csv [N_REAL] [NPROC]
"""
import os
import logging
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from physics import ZTF_WAVE, band_features, colour_features  # noqa: E402

# Flare-epoch counts measured from the 31 Hubble objects (those with >= 1)
HST_EPOCH_POOL = [4, 4, 2, 1, 5, 2, 1, 4, 4, 1, 4, 2, 5, 3, 3, 2, 2, 2, 3, 2, 2, 3, 5, 2, 3, 4, 1, 3, 3]
META = os.environ["TDESCORE_DATA"] + "/combined_metadata.json"
SFD = os.environ["TDESCORE_DATA"] + "/sfdmap/sfddata-master"


def ebv_map():
    import sfdmap
    return sfdmap.SFDMap(SFD)


def mw_correct(wave, ebv):
    import extinction
    return extinction.fitzpatrick99(np.array([float(wave)]), 3.1 * ebv)[0]


_SFD = None


def simulate(args):
    name, ra, dec, z, label, bts_class, n_real, seed = args
    global _SFD
    from tdescore.alerts import load_source_clean
    if _SFD is None:
        _SFD = ebv_map()
    try:
        d = load_source_clean(name)
    except Exception:  # noqa
        return []
    d = d[d["fid"].isin([1, 2])]
    if len(d) == 0:
        return []
    ebv = _SFD.ebv(ra, dec)
    a = {fid: mw_correct(w, ebv) for fid, w in ZTF_WAVE.items()}
    d = d.assign(night=np.floor(d["mjd"].astype(float)),
                 flux=10 ** (-0.4 * (d["magpsf"].astype(float) - d["fid"].map(a) - 23.9)))
    nights = d.groupby(["night", "fid"]).agg(mjd=("mjd", "mean"), flux=("flux", "mean")).reset_index()
    table = nights.pivot(index="night", columns="fid", values="flux")
    tmid = nights.groupby("night")["mjd"].mean()
    all_nights = table.index.to_numpy()

    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_real):
        n_ep = min(int(rng.choice(HST_EPOCH_POOL)), len(all_nights))
        chosen = np.sort(rng.choice(all_nights, n_ep, replace=False))
        sub = table.loc[chosen]
        epochs = []
        for night, row in sub.iterrows():
            if 1 in row and 2 in row and np.isfinite(row.get(1)) and np.isfinite(row.get(2)):
                epochs.append((tmid[night], [ZTF_WAVE[1], ZTF_WAVE[2]], [row[1], row[2]]))
        feats = {"ztf_name": name, "real": r, "class": label, "bts_class": bts_class, "z": z,
                 "n_epochs": n_ep, "n_colour_epochs": len(epochs)}
        feats.update(colour_features(epochs, z))
        counts = {fid: int(sub[fid].notna().sum()) if fid in sub else 0 for fid in (1, 2)}
        best = max(counts.values())
        fid = int(rng.choice([f for f, c in counts.items() if c == best]))
        sel = sub[fid].dropna() if fid in sub else pd.Series(dtype=float)
        feats.update(band_features(tmid[sel.index].to_numpy(), sel.to_numpy(), ZTF_WAVE[fid], z))
        feats["band"] = "g" if fid == 1 else "r"
        rows.append(feats)
    return rows


def main():
    out, n_real = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 10
    nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    meta = pd.read_json(META)
    meta["z"] = pd.to_numeric(meta["bts_redshift"], errors="coerce")
    meta = meta[meta["z"] > 0]
    meta["label"] = meta["bts_class"].astype(str).str.startswith("TDE")
    jobs = [(r.ztf_name, float(r.ra), float(r.dec), float(r.z), bool(r.label), r.bts_class, n_real, i)
            for i, r in enumerate(meta.itertuples())]
    rows = []
    with Pool(nproc) as pool:
        for i, res in enumerate(pool.imap_unordered(simulate, jobs, chunksize=8), 1):
            rows += res
            if i % 500 == 0:
                print(f"{i}/{len(jobs)} objects", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"{df['ztf_name'].nunique()} objects, {len(df)} realisations, "
          f"{df.groupby('ztf_name')['class'].first().sum()} TDEs; "
          f"realisations with colour: {(df['logT_peak'].notna()).mean():.0%}")


if __name__ == "__main__":
    main()
