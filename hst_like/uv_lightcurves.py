"""
Build one table of Swift UVOT light curves (rest-frame UV + optical) for
labelled TDEs and supernovae.

Sources (both public, on GitHub):
  * SOUSA, the Swift Optical/Ultraviolet Supernova Archive (Brown et al. 2014),
    github.com/pbrown801/SOUSA: one pipeline, host-galaxy subtracted.
  * Open TDE Catalog, github.com/astrocatalogs/tde-1980-2025: Swift UVOT
    points from the literature (used only for TDEs that SOUSA lacks).

Output: CSV with name, label (TDE / SN type), z, ra, dec, mjd, band,
flux_ujy (AB, Milky Way extinction corrected, nightly mean per band).

usage: python uv_lightcurves.py SOUSA_DIR TDE_CATALOG_DIR SFD_DIR OUT.csv
"""
import glob
import json
import os
import re
import sys

import extinction
import numpy as np
import pandas as pd
import sfdmap
from astropy.coordinates import SkyCoord
import astropy.units as u

# UVOT effective wavelengths (Angstrom) and AB - Vega offsets (Breeveld et al. 2011)
UVOT_WAVE = {"UVW2": 2030., "UVM2": 2231., "UVW1": 2634., "U": 3501., "B": 4329., "V": 5402.}
AB_MINUS_VEGA = {"UVW2": 1.73, "UVM2": 1.69, "UVW1": 1.51, "U": 1.02, "B": -0.13, "V": -0.01}
OTDE_BAND = {"W2": "UVW2", "M2": "UVM2", "W1": "UVW1", "UVW2": "UVW2", "UVM2": "UVM2",
             "UVW1": "UVW1", "U": "U", "B": "B", "V": "V"}

sousa_dir, tde_dir, sfd_dir, out_csv = sys.argv[1:5]
SFD = sfdmap.SFDMap(sfd_dir)


def norm(name):
    return re.sub(r"^(SN|AT)", "", name.replace(" ", "")).lower()


def sousa_file(name):
    """Best SOUSA file for a source: galaxy-subtracted, newest pipeline version."""
    files = [f for f in glob.glob(f"{sousa_dir}/data/{name}_uvot*.dat")
             if "nogalsub" not in f and "nosub" not in f]
    return sorted(files)[-1] if files else None


def read_sousa(path):
    rows = []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        if p[0] in UVOT_WAVE and p[2] != "NULL":
            try:
                float(p[1]), float(p[2]), float(p[3])
            except ValueError:
                continue
            rows.append((float(p[1]), p[0], float(p[2]) + AB_MINUS_VEGA[p[0]], float(p[3])))
    return pd.DataFrame(rows, columns=["mjd", "band", "mag_ab", "err"])


def radec(ra, dec):
    try:
        c = SkyCoord(str(ra).strip("'"), str(dec).strip("'"),
                     unit=(u.hourangle, u.deg) if ":" in str(ra) else (u.deg, u.deg))
        return c.ra.deg, c.dec.deg
    except Exception:  # noqa
        return np.nan, np.nan


# ---- TDEs from the Open TDE Catalog ---------------------------------------
sources = []
tde_names = set()
for f in sorted(glob.glob(f"{tde_dir}/*.json")):
    name, v = next(iter(json.load(open(f)).items()))
    z = float(v["redshift"][0]["value"]) if v.get("redshift") else np.nan
    ra, dec = (radec(v["ra"][0]["value"], v["dec"][0]["value"]) if v.get("ra") else (np.nan, np.nan))
    aliases = {norm(a["value"]) for a in v.get("alias", [])} | {norm(name)}
    tde_names |= aliases
    lc = None
    for a in [name] + [a["value"] for a in v.get("alias", [])]:
        sf = sousa_file(a.replace(" ", ""))
        if sf:
            lc, src = read_sousa(sf), "SOUSA"
            break
    if lc is None:
        rows = []
        for p in v.get("photometry", []):
            b = OTDE_BAND.get(p.get("band"))
            if (b is None or p.get("upperlimit") or "magnitude" not in p
                    or p.get("instrument") != "UVOT" or p.get("telescope") not in ("Swift", None)):
                continue
            m = float(p["magnitude"])
            m += 0.0 if p.get("system") == "AB" else AB_MINUS_VEGA[b]   # UVOT default is Vega
            rows.append((float(p["time"]), b, m, float(p.get("e_magnitude", 0.1))))
        lc, src = pd.DataFrame(rows, columns=["mjd", "band", "mag_ab", "err"]), "OTDE"
    sources.append(dict(name=name, label="TDE", z=z, ra=ra, dec=dec, lc=lc, src=src))

# ---- Supernovae from SOUSA ---------------------------------------------------
meta = pd.read_csv(f"{sousa_dir}/database/CombinedTrimmedAllSwiftSNlist2026.csv", usecols=range(10), dtype=str)
meta = meta.drop_duplicates("SNname")
for r in meta.itertuples():
    t = str(r.type).strip()
    if t in ("", "nan", "TDE", "SN", "LBV") or norm(r.SNname) in tde_names:
        continue
    sf = sousa_file(r.SNname)
    z = pd.to_numeric(r.redshift, errors="coerce")
    if sf is None or not z > 0:
        continue
    ra, dec = radec(r.SNra, r.SNdec)
    sources.append(dict(name=r.SNname, label=t, z=z, ra=ra, dec=dec, lc=read_sousa(sf), src="SOUSA"))

# ---- fluxes, MW extinction, nightly means ----------------------------------
out = []
for s in sources:
    lc = s["lc"]
    if lc.empty or not s["z"] > 0 or not np.isfinite(s["ra"]):
        continue
    ebv = SFD.ebv(s["ra"], s["dec"])
    a = {b: extinction.fitzpatrick99(np.array([w]), 3.1 * ebv)[0] for b, w in UVOT_WAVE.items()}
    lc = lc.assign(flux_ujy=10 ** (-0.4 * (lc["mag_ab"] - lc["band"].map(a) - 23.9)),
                   night=np.floor(lc["mjd"]))
    n = lc.groupby(["night", "band"]).agg(mjd=("mjd", "mean"), flux_ujy=("flux_ujy", "mean")).reset_index()
    n = n.assign(name=s["name"], label=s["label"], z=s["z"], ra=s["ra"], dec=s["dec"], src=s["src"])
    out.append(n)
df = pd.concat(out, ignore_index=True)
# keep sources with >= 3 nights that have >= 2 UVOT bands
good = df.groupby(["name", "night"]).size().ge(2).groupby("name").sum().ge(3)
df = df[df["name"].isin(good[good].index)]
df.to_csv(out_csv, index=False)
lab = df.groupby("name")["label"].first()
print(f"{lab.size} sources: {(lab == 'TDE').sum()} TDEs, {(lab != 'TDE').sum()} SNe")
print(lab.value_counts().head(15).to_string())
print(df[df.label == "TDE"].groupby("name").agg(z=("z", "first"), src=("src", "first"), nights=("night", "nunique")).to_string())
