"""
Download public ZTF alert data from the Fink broker for every source in
bts_classified_sources.csv, and save it in the JSON format tdescore reads
(one file per source: [{"objectId", "candidate", "prv_candidates"}]).

Usage:
    python fetch_fink_alerts.py --limit 20     # quick test (TDEs come first)
    python fetch_fink_alerts.py                # everything (resumable)

Re-running skips sources that are already downloaded, so you can stop it
(Ctrl+C) and start it again at any time. At the end it writes
fink_alerts.zip, which is the file to upload.

Needs only: python >= 3.9, pandas, requests
"""
import argparse
import json
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

FINK_URL = "https://api.ztf.fink-portal.org/api/v1/objects"
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "fink_alerts"
FAILED_LOG = HERE / "fink_failed.txt"

# Alert fields tdescore uses; we warn if Fink does not return them
NEEDED = ["jd", "fid", "magpsf", "sigmapsf", "isdiffpos", "rb", "distnr", "nbad",
          "fwhm", "diffmaglim", "sumrat", "classtar", "chipsf", "sharpnr", "chinr",
          "magdiff", "elong", "scorr", "sgscore1", "distpsnr1", "ra", "dec"]


def fetch(oid: str, session: requests.Session) -> list[dict]:
    err = ""
    for attempt in range(5):
        try:
            r = session.post(
                FINK_URL,
                json={"objectId": oid, "withupperlim": "True", "output-format": "json"},
                timeout=(15, 120),
            )
            if r.status_code == 200:
                return r.json()
            err = f"HTTP {r.status_code}: {r.text[:150].strip()}"
            # server errors / throttling: back off much longer
            wait = 30 * 2 ** attempt if r.status_code in (429, 500, 502, 503, 504) else 5
        except (requests.RequestException, ValueError) as exc:
            err = str(exc)[:150]
            wait = 15 * (attempt + 1)
        if attempt < 4:
            time.sleep(wait)
    raise RuntimeError(err)


def to_tdescore_format(oid: str, rows: list[dict]) -> list[dict]:
    """Strip Fink's 'i:' prefixes; upper limits lose magpsf/isdiffpos so
    tdescore treats them as limits, not detections."""
    dets, limits = [], []
    for row in rows:
        tag = row.get("d:tag", "valid")
        cand = {k[2:]: v for k, v in row.items() if k.startswith("i:")}
        if tag == "upperlim":
            cand.pop("magpsf", None)
            cand.pop("isdiffpos", None)
            limits.append(cand)
        else:  # "valid" and "badquality": tdescore's own cleaning filters these
            dets.append(cand)
    if not dets:
        return [None]
    dets.sort(key=lambda c: c["jd"], reverse=True)
    latest = dets[0]
    return [{
        "objectId": oid,
        "candidate": latest,
        "prv_candidates": dets[1:] + limits,
        "source": "fink",
    }]


def work(oid: str, session: requests.Session) -> tuple[str, str]:
    path = OUT_DIR / f"{oid}.json"
    if path.exists():
        return oid, "skip"
    rows = fetch(oid, session)
    data = to_tdescore_format(oid, rows)
    path.write_text(json.dumps(data))
    if data[0] is None:
        return oid, "no data"
    return oid, f"{len(data[0]['prv_candidates']) + 1} rows"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="bts_classified_sources.csv",
                    help="CSV with a ZTFID column (default: bts_classified_sources.csv)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N sources")
    ap.add_argument("--threads", type=int, default=1, help="parallel requests (be polite)")
    args = ap.parse_args()

    src_file = Path(args.sources)
    if not src_file.is_absolute():
        src_file = HERE / src_file
    sources = pd.read_csv(src_file)["ZTFID"].tolist()
    if args.limit:
        sources = sources[: args.limit]
    OUT_DIR.mkdir(exist_ok=True)

    failed = []
    session = requests.Session()
    with ThreadPoolExecutor(args.threads) as pool:
        futures = {pool.submit(work, oid, session): oid for oid in sources}
        for i, fut in enumerate(as_completed(futures), 1):
            oid = futures[fut]
            try:
                _, msg = fut.result()
            except Exception as exc:  # noqa: BLE001
                msg = f"FAILED ({exc})"
                failed.append(oid)
            print(f"[{i}/{len(sources)}] {oid}: {msg}", flush=True)
            time.sleep(0.5)  # be gentle with the Fink servers

    FAILED_LOG.write_text("\n".join(failed))

    # Check that the fields tdescore needs came through
    wanted = set(sources)
    files = sorted(f for f in OUT_DIR.glob("*.json") if f.stem in wanted)
    seen = set()
    for f in files[:50]:
        d = json.loads(f.read_text())[0]
        if d:
            seen |= set(d["candidate"])
    missing = [k for k in NEEDED if k not in seen]

    zip_path = HERE / ("fink_alerts.zip" if src_file.name == "bts_classified_sources.csv"
                       else f"fink_alerts_{src_file.stem}.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f"fink_alerts/{f.name}")
        z.write(FAILED_LOG, FAILED_LOG.name)

    print(f"\nDone: {len(files)} files, {len(failed)} failed (listed in {FAILED_LOG.name})")
    if missing:
        print(f"WARNING: these fields were not returned by Fink: {missing}")
    print(f"Upload this file: {zip_path}")
    if failed:
        print("Tip: run the script again to retry the failed ones.")
        sys.exit(1)


if __name__ == "__main__":
    main()
