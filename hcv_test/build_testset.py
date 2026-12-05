"""
Real labelled test set from the Hubble Catalog of Variables (HCV, MAST).

Labels for HCV variable candidates (AutoClass >= 1):
  AGN      : within 0.6" of a spectroscopically classified Milliquas AGN/quasar (types Q, A, B, K, N)
  SN / TDE : within 1.0" of a TNS-classified transient (SN* / TDE), or of a typed
             supernova in the Open Supernova Catalog (osc_positions.py; includes the
             HST surveys: GOODS/PANS, CANDELS, CLASH, SCP See Change)
  ARTIFACT : HCV expert class 4 ("possible artifact")
Redshifts from Milliquas / TNS when given.

usage: python build_testset.py HCV_VAR.csv MILLIQUAS.txt TNS_PUBLIC.csv OSC.csv OUT.csv
"""
import sys

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord

hcv_csv, mq_txt, tns_csv, osc_csv, out_csv = sys.argv[1:6]
hcv = pd.read_csv(hcv_csv)
src = hcv.groupby("MatchID").agg(ra=("RA", "first"), dec=("Dec", "first"), expert=("ExpertClass", "max"),
                                 autoclass=("AutoClass", "max"), n_filters=("Filter", "nunique")).reset_index()
c_hcv = SkyCoord(src["ra"].to_numpy() * u.deg, src["dec"].to_numpy() * u.deg)

# Milliquas (fixed width)
rows = []
for line in open(mq_txt, encoding="latin-1"):
    try:
        ra, dec = float(line[0:11]), float(line[11:23])
    except ValueError:
        continue
    rows.append((ra, dec, line[25:50].strip(), line[51:55].strip(), line[76:82].strip()))
mq = pd.DataFrame(rows, columns=["ra", "dec", "name", "type", "z"])
mq = mq[mq["type"].str[:1].isin(list("QABKN"))]
mq["z"] = pd.to_numeric(mq["z"], errors="coerce")
c_mq = SkyCoord(mq["ra"].to_numpy() * u.deg, mq["dec"].to_numpy() * u.deg)

tns = pd.read_csv(tns_csv, skiprows=1, low_memory=False)
tns = tns[tns["type"].astype(str).str.match(r"^(SN|TDE)")]
c_tns = SkyCoord(tns["ra"].to_numpy() * u.deg, tns["declination"].to_numpy() * u.deg)

out = src.copy()
i, sep, _ = c_hcv.match_to_catalog_sky(c_mq)
m = sep.arcsec < 0.6
out.loc[m, "label"] = "AGN"
out.loc[m, "known_name"] = mq["name"].to_numpy()[i[m]]
out.loc[m, "known_type"] = mq["type"].to_numpy()[i[m]]
out.loc[m, "z"] = mq["z"].to_numpy()[i[m]]
out.loc[m, "sep_arcsec"] = sep.arcsec[m]

i, sep, _ = c_hcv.match_to_catalog_sky(c_tns)
m = (sep.arcsec < 1.0) & out["label"].isna().to_numpy()
t = tns["type"].astype(str).to_numpy()[i[m]]
out.loc[m, "label"] = np.where(pd.Series(t).str.startswith("TDE"), "TDE", "SN")
out.loc[m, "known_name"] = (tns["name_prefix"].astype(str) + tns["name"].astype(str)).to_numpy()[i[m]]
out.loc[m, "known_type"] = t
out.loc[m, "z"] = pd.to_numeric(tns["redshift"], errors="coerce").to_numpy()[i[m]]
out.loc[m, "sep_arcsec"] = sep.arcsec[m]

osc = pd.read_csv(osc_csv)
typ = osc["type"].fillna("").astype(str)
osc = osc[(typ != "") & ~typ.str.contains("AGN|Candidate|LBV|nova|Variable|QSO", case=False)]
c_osc = SkyCoord(osc["ra"].to_numpy() * u.deg, osc["dec"].to_numpy() * u.deg)
i, sep, _ = c_hcv.match_to_catalog_sky(c_osc)
m = (sep.arcsec < 1.0) & out["label"].isna().to_numpy()
t = osc["type"].astype(str).to_numpy()[i[m]]
out.loc[m, "label"] = np.where(pd.Series(t).str.contains("TDE"), "TDE", "SN")
out.loc[m, "known_name"] = osc["name"].to_numpy()[i[m]]
out.loc[m, "known_type"] = t
out.loc[m, "z"] = pd.to_numeric(osc["z"], errors="coerce").to_numpy()[i[m]]
out.loc[m, "sep_arcsec"] = sep.arcsec[m]

m = out["label"].isna() & (out["expert"] == 4)
out.loc[m, "label"] = "ARTIFACT"
out = out[out["label"].notna()]
out.to_csv(out_csv, index=False)
print(out["label"].value_counts().to_string())
print(out.groupby("label")["z"].agg(["count", "median"]).round(3).to_string())
print(out[out.label.isin(["SN", "TDE"])][["MatchID", "known_name", "known_type", "z", "sep_arcsec"]].to_string(index=False))
