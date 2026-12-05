"""
Build a list of extra spectroscopically classified ZTF transients from the
Transient Name Server (TNS), to add to the BTS training sample.

Keeps objects that
  * have a TNS classification (TDEs and everything else, so the training set
    is not biased toward faint TDEs),
  * have a ZTF internal name,
  * were discovered after 2019-10-15 (Fink coverage),
  * are not already in bts_classified_sources.csv.

Output: tns_extra_sources.csv (same columns as bts_classified_sources.csv),
which fetch_fink_alerts.py can then download:

    python tns_extra_sources.py --tns-id 12345 --bot-name my_bot --api-key XXXX
    python fetch_fink_alerts.py --sources tns_extra_sources.csv

Needs: python >= 3.9, pandas, requests
"""
import argparse
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
URL = "https://www.wis-tns.org/system/files/tns_public_objects/tns_public_objects.csv.zip"
FINK_START = "2019-10-15"
ZTF_RE = re.compile(r"ZTF\d{2}[a-z]{7}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tns-id", required=True, help="your TNS bot ID (a number)")
    ap.add_argument("--bot-name", required=True, help="your TNS bot name")
    ap.add_argument("--api-key", required=True, help="your TNS bot API key")
    args = ap.parse_args()

    marker = {"tns_id": int(args.tns_id), "type": "bot", "name": args.bot_name}
    print("Downloading TNS public objects (about 30-60 MB)...", flush=True)
    r = requests.post(
        URL,
        headers={"User-Agent": "tns_marker" + json.dumps(marker)},
        data={"api_key": args.api_key},
        timeout=600,
    )
    if r.status_code != 200 or not r.content.startswith(b"PK"):
        print(f"Download failed: HTTP {r.status_code}\n{r.text[:300]}")
        sys.exit(1)

    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        tns = pd.read_csv(z.open(name), skiprows=1, low_memory=False)
    print(f"{len(tns)} TNS objects")

    tns = tns[tns["type"].notna() & (tns["type"].astype(str).str.strip() != "")]
    tns["ZTFID"] = tns["internal_names"].astype(str).str.extract(f"({ZTF_RE.pattern})", expand=False)
    tns = tns[tns["ZTFID"].notna()]
    tns = tns[tns["discoverydate"].astype(str) >= FINK_START]

    bts = pd.read_csv(HERE / "bts_classified_sources.csv")
    tns = tns[~tns["ZTFID"].isin(set(bts["ZTFID"]))]
    tns = tns.drop_duplicates("ZTFID")

    out = pd.DataFrame({
        "ZTFID": tns["ZTFID"],
        "IAUID": tns["name_prefix"].astype(str) + tns["name"].astype(str),
        "RA": tns["ra"],
        "Dec": tns["declination"],
        "type": tns["type"],
        "redshift": tns["redshift"],
        "discoverydate": tns["discoverydate"],
        "is_tde": tns["type"].astype(str).str.startswith("TDE"),
    }).sort_values(["is_tde", "ZTFID"], ascending=[False, True])

    path = HERE / "tns_extra_sources.csv"
    out.to_csv(path, index=False)
    print(f"Wrote {len(out)} extra classified ZTF sources ({int(out['is_tde'].sum())} TDEs) to {path.name}")
    print("Most common classes:", out["type"].value_counts().head(8).to_dict())
    print("\nNext: python fetch_fink_alerts.py --sources tns_extra_sources.csv")


if __name__ == "__main__":
    main()
