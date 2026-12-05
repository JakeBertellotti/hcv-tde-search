"""
Host-catalogue crossmatches for the training sources, written into tdescore's
own cache folders in the formats its parsers read.

  PS1 (MAST)        : tdescore.download.mast.download_panstarrs_data, unchanged
  Gaia DR3 (ESA)    : one TAP upload crossmatch instead of 6000 cone searches;
                      nearest source within 1.5" (as tdescore), same columns
  CatWISE2020 (IRSA): TAP upload crossmatch, nearest within 2" (as tdescore);
                      tdescore uses NOIRLab Data Lab for the same catalogue
  PS1-STRM          : skipped (tdescore gets it from ZTF-internal Kowalski)

usage: python crossmatch.py {table|ps1 CHUNK NCHUNK|gaia|catwise}
"""
import os
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.table import Table
import astropy.units as u

warnings.filterwarnings("ignore")

from tdescore.paths import data_dir  # noqa: E402
from tdescore.raw.table import raw_source_path  # noqa: E402

FINK_START_MJD = 58790.0


def build_table():
    d = pd.read_csv(os.environ.get("BTS_SOURCES", "bts_classified_sources.csv"))
    b = pd.read_csv(os.environ.get("BTS_ALL", "bts_all.csv"))[["ZTFID", "peakt"]]
    d = d.merge(b, on="ZTFID")
    d["peak_mjd"] = d["peakt"] + 2458000 - 2400000.5
    d = d[d["peak_mjd"] > FINK_START_MJD + 20].copy()
    c = SkyCoord(d["RA"], d["Dec"], unit=(u.hourangle, u.deg))
    out = pd.DataFrame({"ztf_name": d["ZTFID"], "ra": c.ra.deg, "dec": c.dec.deg})
    out.reset_index(drop=True).to_json(raw_source_path)
    print(len(out), "sources ->", raw_source_path)


def load():
    src = pd.read_json(raw_source_path)
    if "distnr" in src.columns:  # after alert extraction: nuclear sample only
        src = src[src["distnr"].astype(float) < 1.0]
    return src


def nearest_per_source(res: pd.DataFrame) -> pd.DataFrame:
    res = res.sort_values("dist_arcsec")
    return res.drop_duplicates("ztf_name")


def write_cache(src, matches, path_fn, cols):
    matches = matches.set_index("ztf_name")
    n = 0
    for name in src["ztf_name"]:
        if name in matches.index:
            row = matches.loc[name]
            res = {}
            for k in cols:
                v = row[k]
                if isinstance(v, (np.floating, float)) and np.isnan(v):
                    v = None
                elif isinstance(v, np.generic):
                    v = v.item()
                res[k] = v
            n += 1
        else:
            res = {}
        path_fn(name).write_text(json.dumps(res))
    print(f"wrote {len(src)} cache files, {n} with a match")


def gaia():
    """Gaia DR3 via MAST (ESA archive rate-limits this network); nearest within 1.5"."""
    from concurrent.futures import ThreadPoolExecutor
    from astroquery.mast import Catalogs
    from tdescore.download.gaia import gaia_path
    from tdescore.combine.parse_gaia import GAIA_COPY_KEYS

    src = load()
    keys = GAIA_COPY_KEYS + ["parallax", "source_id", "distance"]

    def one(row):
        path = gaia_path(row.ztf_name)
        if path.exists():
            return
        for attempt in range(4):
            try:
                t = Catalogs.query_region(f"{row.ra} {row.dec}", radius=1.5 / 3600,
                                          catalog="Gaia", version=3)
                break
            except Exception as exc:  # noqa
                err = exc
                time.sleep(5 * (attempt + 1))
        else:
            print("FAILED", row.ztf_name, err, flush=True)
            return
        res = {}
        if len(t):
            r = t[np.argmin(t["distance"])]
            for k in keys:
                v = r[k]
                v = None if np.ma.is_masked(v) else (v.item() if isinstance(v, np.generic) else v)
                res[k] = v
        path.write_text(json.dumps(res, default=str))

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, src.itertuples()))
    print("gaia done")


def catwise():
    """IRSA Simple Cone Search per source, 8 threads, nearest within 2 arcsec."""
    import io
    import requests
    from astropy.io.votable import parse_single_table
    from concurrent.futures import ThreadPoolExecutor
    from tdescore.download.catwise import catwise_path

    src = load()
    session = requests.Session()

    def one(row):
        path = catwise_path(row.ztf_name)
        if path.exists():
            return
        params = {"table": "catwise_2020", "RA": row.ra, "DEC": row.dec, "SR": 2.0 / 3600}
        for attempt in range(4):
            try:
                r = session.get("https://irsa.ipac.caltech.edu/SCS", params=params, timeout=60)
                r.raise_for_status()
                t = parse_single_table(io.BytesIO(r.content)).to_table(use_names_over_ids=True)
                break
            except Exception as exc:  # noqa
                err = exc
                time.sleep(5 * (attempt + 1))
        else:
            print("FAILED", row.ztf_name, err, flush=True)
            return
        res = {}
        if len(t):
            sep = SkyCoord(t["ra"], t["dec"], unit="deg").separation(
                SkyCoord(row.ra, row.dec, unit="deg")).arcsec
            r0 = t[int(np.argmin(sep))]
            for k in ["w1mpro", "w2mpro", "w1rchi2"]:
                v = r0[k]
                res[k] = None if np.ma.is_masked(v) else float(v)
            res["dist_arcsec"] = float(np.min(sep))
        path.write_text(json.dumps(res))

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, src.itertuples()))
    print("catwise done")


def ps1(chunk, nchunk):
    from tdescore.download.mast import download_panstarrs_data
    src = load()
    n = len(src)
    download_panstarrs_data(src.iloc[chunk * n // nchunk:(chunk + 1) * n // nchunk])


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "table":
        build_table()
    elif step == "gaia":
        gaia()
    elif step == "catwise":
        catwise()
    elif step == "ps1":
        ps1(int(sys.argv[2]), int(sys.argv[3]))
