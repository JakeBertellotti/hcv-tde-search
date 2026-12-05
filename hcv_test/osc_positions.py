"""Extract name, position, type, redshift from Open Supernova Catalog JSON files.
usage: python osc_positions.py OUT.csv REPO_DIR [REPO_DIR ...]"""
import glob
import json
import sys

import astropy.units as u
import pandas as pd
from astropy.coordinates import SkyCoord

rows = []
for repo in sys.argv[2:]:
    for f in glob.glob(f"{repo}/*.json"):
        try:
            name, v = next(iter(json.load(open(f)).items()))
        except Exception:  # noqa
            continue
        if not v.get("ra") or not v.get("dec"):
            continue
        typ = v.get("claimedtype", [{}])[0].get("value", "") if v.get("claimedtype") else ""
        z = v.get("redshift", [{}])[0].get("value") if v.get("redshift") else None
        aliases = ";".join(a["value"] for a in v.get("alias", []))
        rows.append((name, v["ra"][0]["value"], v["dec"][0]["value"], typ, z, aliases))
df = pd.DataFrame(rows, columns=["name", "ra_s", "dec_s", "type", "z", "aliases"])
c = SkyCoord(df["ra_s"].tolist(), df["dec_s"].tolist(), unit=(u.hourangle, u.deg))
df["ra"], df["dec"] = c.ra.deg, c.dec.deg
df.to_csv(sys.argv[1], index=False)
print(len(df), "SNe with positions;", df["type"].str.contains("TDE").sum(), "TDE-typed")
