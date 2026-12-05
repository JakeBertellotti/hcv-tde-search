"""Add TNS-classified ZTF transients to a copy of the tdescore data folder (TDESCORE_DATA), kept apart from the BTS-only model.

1. Labels: the public TNS object table (tns_public_objects.csv, header on line 2). The ZTF name is taken from internal_names.
   Objects with a TNS type that have a Fink alert file are kept. Objects already in the BTS sample are dropped.
2. Alerts: the Fink JSON files (fetch_fink_alerts.py --sources ...) are copied into TDESCORE_DATA/kowalski/. Null
   fields are removed, and numeric strings are converted to numbers (integer fields to int), as tdescore expects.
3. The labels are appended to TDESCORE_DATA/nuclear_sample.csv. The alert summary is built with tdescore's own
   combine_raw_source_data and merged with the existing BTS raw_sources.json.

usage: TDESCORE_DATA=DIR python prepare_tns.py tns_public_objects.csv FINK_ALERT_DIR OUT_LABELS.csv
DIR must already hold the BTS run (nuclear_sample.csv, raw_sources.json, kowalski/)."""
import json, os, shutil, sys
import pandas as pd

tns_csv, fink_dir, out_labels = sys.argv[1:4]
D = os.environ["TDESCORE_DATA"]

# ---- 1. labels ----
T = pd.read_csv(tns_csv, skiprows=1, low_memory=False)
ids = set(x[:-5] for x in os.listdir(fink_dir) if x.endswith(".json"))
T["ztf"] = T.internal_names.fillna("").str.findall(r"ZTF\d{2}[a-z]{7}")
E = T.explode("ztf"); E = E[E.ztf.isin(ids) & E.type.notna()]
E = E.sort_values("lastmodified").drop_duplicates("ztf", keep="last")
bts = set(pd.read_csv(f"{D}/nuclear_sample.csv").ztf_name)
E = E[~E.ztf.isin(bts)]
lab = pd.DataFrame({"ztf_name": E.ztf, "bts_class": E.type, "bts_redshift": E.redshift, "tns_name": E.name_prefix + E.name,
                    "ra": E.ra, "dec": E.declination})
lab.to_csv(out_labels, index=False)
print(len(lab), "labelled; TDE:", lab.bts_class.str.startswith("TDE").sum())

# ---- 2. alerts ----
KEEP = {"isdiffpos", "objectId", "pdiffimfilename", "programpi", "ssnamenr", "rbversion", "drbversion", "tooflag",
        "fink_broker_version", "fink_science_version", "publisher", "schemavsn"}
INT = {"fid", "field", "rcid", "pid", "nid", "candid", "programid", "nbad", "nmatches", "ndethist", "ncovhist", "neargaia",
       "tblid", "nframesref"}


def conv(k, v):
    if not isinstance(v, str) or k in KEEP:
        return v
    try:
        x = float(v)
        return int(x) if k in INT and x == int(x) else x
    except ValueError:
        return v


have = []
for z in lab.ztf_name:
    d = json.load(open(f"{fink_dir}/{z}.json"))
    if not d or d[0] is None:
        continue
    d[0]["candidate"] = {k: conv(k, v) for k, v in d[0]["candidate"].items() if v is not None}
    d[0]["prv_candidates"] = [{k: conv(k, v) for k, v in c.items() if v is not None} for c in d[0]["prv_candidates"]]
    json.dump(d, open(f"{D}/kowalski/{z}.json", "w")); have.append(z)
print("alerts copied", len(have), "of", len(lab))

# ---- 3. labels + alert summary, merged with BTS ----
src = lab[lab.ztf_name.isin(have)][["ztf_name", "bts_class", "bts_redshift"]]
pd.concat([pd.read_csv(f"{D}/nuclear_sample.csv"), src]).to_csv(f"{D}/nuclear_sample.csv", index=False)
shutil.copy(f"{D}/raw_sources.json", f"{D}/raw_sources_bts_extracted.json")
from tdescore.raw.extract import combine_raw_source_data  # noqa: E402  (writes TDESCORE_DATA/raw_sources.json)
combine_raw_source_data(src.reset_index(drop=True))
a = pd.read_json(f"{D}/raw_sources_bts_extracted.json"); b = pd.read_json(f"{D}/raw_sources.json")
m = pd.concat([a, b], ignore_index=True); m.to_json(f"{D}/raw_sources.json")
nuc = m.distnr.astype(float) < 1
print("merged", len(a), "+", len(b), "=", len(m), "| nuclear", nuc.sum(), "| nuclear TDE", (nuc & m.bts_class.astype(str).str.startswith("TDE")).sum())
