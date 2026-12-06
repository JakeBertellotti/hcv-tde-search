"""Per-visit movies (image + cut + MagAper2) for the robust-search candidates, drawn by hcv-tde's
scripts/profile_movies.py (unchanged) with --photocentre: the image panel and the cut are centred on the
light-weighted centroid of the registered median of all visits (iterated to < 0.01 px).
This wrapper only supplies what profile_movies normally reads from hcv-tde's data/ folder:
  coordinates  from the candidate lists (RA, Dec)
  light curves from the HCV light curves used by the search (CSV/pickle; MatchID, Filter, MJD, CorrMag, MagErr)
  labels       "rank N, dchi2r X" from the candidate list
Per-image HSC photometry (40" cone) and HLA cutouts are fetched from MAST / HLA by profile_movies itself.
usage: python make_candidate_movies.py HCV_TDE_REPO OUT_DIR NPROC CANDIDATES.csv [...] -- LC_FILE [LC_FILE ...]
Output: OUT_DIR/profile_movies/<MatchID>/<band>.gif (+ frames_*.csv) and OUT_DIR/profile_movies/index.html"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path
import pandas as pd

a = sys.argv[1:]
repo, outdir, nproc = Path(a[0]), Path(a[1]), int(a[2])
k = a.index("--"); cand_files, lc_files = a[3:k], a[k + 1:]
sys.argv = [sys.argv[0], "--photocentre"]            # profile_movies reads its flags at import
sys.path[:0] = [str(repo / "scripts"), str(repo / "src")]
import profile_movies as pmv                         # noqa: E402

pmv.CACHE = outdir / "candidate_review"
pmv.OUT = outdir / "profile_movies"
C = pd.concat([pd.read_csv(f) for f in cand_files]).sort_values("dchi2r", ascending=False).drop_duplicates("MatchID")
C["rank"] = range(1, len(C) + 1)
ids = C.MatchID.astype(int).tolist()
HOSTS = C.rename(columns={"MatchID": "match_id", "RA": "ra", "Dec": "dec"}).set_index("match_id")[["ra", "dec"]]
src = C.set_index("MatchID")
CL = pd.DataFrame({"label": [f"rank {int(r.rank)}, dchi2r {r.dchi2r:.0f}, {'HCV-flagged' if r.hcv else 'not HCV-flagged'}"
                             for r in C.itertuples()], "z_host": ""}, index=pd.Index(ids, name="match_id"))
IMS = pd.DataFrame(columns=["match_id", "ImageName", "StartMJD", "band", "MagAper2"])


def load_lc():
    parts = []
    for f in lc_files:
        L = pd.read_pickle(f) if f.endswith(".pkl") else pd.read_csv(f, usecols=["MatchID", "Filter", "MJD", "CorrMag", "MagErr"])
        parts.append(L[L.MatchID.isin(ids)][["MatchID", "Filter", "MJD", "CorrMag", "MagErr"]])
    L = pd.concat(parts).drop_duplicates()
    return L.rename(columns={"MatchID": "match_id", "Filter": "filter", "MJD": "mjd", "CorrMag": "mag", "MagErr": "mag_err"})


LC = load_lc()


def hsc_images(obj, ra, dec):
    """As profile_movies.hsc_images, with the light curve from LC instead of hcv-tde's parquet archive."""
    import types
    import rescreen_flares as rf
    lc = LC[(LC.match_id == obj) & (LC.mag_err <= 0.5)]
    me, _ = rf.image_table(types.SimpleNamespace(match_id=obj, ra=ra, dec=dec), lc)
    return me


pmv.hsc_images = hsc_images

# With the WCS re-anchored (band_movie below), frames start within ~0.3" of each other. A wide registration
# search then only lets cosmic rays in single-visit frames pull a frame by arcseconds, so the search is capped
# here. A frame whose peak hits the cap keeps its re-anchored header WCS (flagged "not registered" in the movie).
pmv.MAX_SHIFT = 0.25
_band_movie = pmv.band_movie


def band_movie(obj, band, g, ra, dec, folder, label, out):
    """Re-anchor each cutout's WCS on the cutout centre, then run profile_movies.band_movie unchanged.
    The HLA cutout service (fitscut) centres each cutout on the requested RA/Dec in HLA's corrected
    astrometry: the galaxy lands within ~0.05" of pixel ((N-1)/2, (N-1)/2) in every drizzled frame.
    But the header WCS it writes is uncorrected: 0.1-0.4" off for CANDELS frames, and up to 2.7" for the
    2002 GOODS programme 9425. With those headers, profile_movies' median holds two copies of the galaxy
    and some frames mis-register. Here CRPIX is shifted so that the centre pixel maps to the requested
    position. Corrected copies go to folder/wcsfix/; the downloaded cutouts are untouched. profile_movies'
    own registration then removes any residual offset."""
    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS
    from astropy.coordinates import SkyCoord
    fixdir = folder / "wcsfix"; fixdir.mkdir(exist_ok=True)
    for n in g.ImageName.unique():
        f = folder / f"{n}.fits"
        if not f.exists():
            continue
        h = fits.open(f)[0]
        if h.data is None:
            continue
        hdr = h.header.copy()
        x, y = (float(v) for v in WCS(hdr).world_to_pixel(SkyCoord(ra, dec, unit="deg")))
        cx, cy = (h.data.shape[1] - 1) / 2, (h.data.shape[0] - 1) / 2
        hdr["CRPIX1"] += cx - x; hdr["CRPIX2"] += cy - y
        hdr["WCSFIX"] = (f"{cx - x:+.2f} {cy - y:+.2f}", "px shift: centre pixel = requested RA/Dec")
        fits.PrimaryHDU(h.data, hdr).writeto(fixdir / f.name, overwrite=True)
    return _band_movie(obj, band, g, ra, dec, fixdir, label, out)


pmv.band_movie = band_movie


def run(obj):
    try:
        return pmv.one(obj, CL, IMS, HOSTS)
    except Exception as e:                              # one object failing shouldn't stop the rest
        return [dict(match_id=obj, error=str(e)[:300])]


if __name__ == "__main__":
    pmv.OUT.mkdir(parents=True, exist_ok=True)
    done = set()
    if (pmv.OUT / "movies.csv").exists():               # resumable: skip objects that already have movies
        prev = pd.read_csv(pmv.OUT / "movies.csv")
        done = set(prev[prev.gif.notna()].match_id) if "gif" in prev else set()
    todo = [m for m in ids if m not in done]
    if os.environ.get("ONLY"):                          # test on selected MatchIDs: ONLY=id1,id2
        todo = [int(x) for x in os.environ["ONLY"].split(",")]
    print(f"{len(ids)} candidates, {len(todo)} to make", flush=True)
    res = []
    with Pool(nproc) as p:
        for n, r in enumerate(p.imap_unordered(run, todo), 1):
            res += r
            ok = sum(1 for x in r if x.get("gif"))
            print(f"[{n}/{len(todo)}] {r[0]['match_id'] if r else '?'}: {ok} movie(s)" +
                  ("" if ok else f"  ({r[0].get('error', 'no frames') if r else 'nothing'})"), flush=True)
            if n % 10 == 0 or n == len(todo):           # save progress + index as we go
                R = pd.DataFrame(res)
                if (pmv.OUT / "movies.csv").exists():
                    prev = pd.read_csv(pmv.OUT / "movies.csv"); R = pd.concat([prev[~prev.match_id.isin(R.match_id)], R])
                R.to_csv(pmv.OUT / "movies.csv", index=False); res = R.to_dict("records")
                if "gif" in R:
                    G = R[R.gif.notna()].copy(); G["match_id"] = G.match_id.astype(int)
                    pmv.index(G, CL)
