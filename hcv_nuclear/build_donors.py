"""CANDELS donor table for the whole-HCV transfer.
One row per HCV-tested CANDELS light curve (MatchID, Filter): MeanCorrMag, CI (median of the source's
measurements), field, and - if the source is a monitored galaxy (same definition as tde_yield.py:
per-field astrometric offset removed, <=0.3" from a 3D-HST v4.1.5 galaxy, use_phot=1, 0.05<z<4,
6<=log M<=12.5) - its z_best and lmass (inG=1); otherwise inG=0.
usage: python build_donors.py WORKDIR HOSTS.csv OUT.csv"""
import sys
import numpy as np, pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
wd, hosts_csv, out = sys.argv[1:4]
S = pd.read_pickle(f"{wd}/summary.pkl"); L = pd.read_pickle(f"{wd}/lc.pkl"); H = pd.read_csv(hosts_csv)
pos = S.groupby("MatchID")[["RA", "Dec"]].first()
c2 = SkyCoord(H.ra.values * u.deg, H.dec.values * u.deg)
idx, sep, _ = SkyCoord(pos.RA.values * u.deg, pos.Dec.values * u.deg).match_to_catalog_sky(c2)
fld = H.field.values[idx]
dra = (H.ra.values[idx] - pos.RA.values) * np.cos(np.radians(pos.Dec.values)) * 3600
dde = (H.dec.values[idx] - pos.Dec.values) * 3600
ra_c, de_c = pos.RA.values.copy(), pos.Dec.values.copy()
for f in np.unique(fld):
    k = (fld == f) & (sep.arcsec < 1.0); kk = fld == f
    ra_c[kk] += np.median(dra[k]) / 3600 / np.cos(np.radians(pos.Dec.values[kk]))
    de_c[kk] += np.median(dde[k]) / 3600
idx, sep, _ = SkyCoord(ra_c * u.deg, de_c * u.deg).match_to_catalog_sky(c2)
pos["z"] = H.z_best.values[idx]; pos["lm"] = H.lmass.values[idx]
ok = (sep.arcsec <= 0.3) & (H.use_phot.values[idx] == 1) & (pos.z > 0.05) & (pos.z < 4) & pos.lm.between(6, 12.5)
pos["inG"] = ok.astype(int)
pos.loc[~ok, ["z", "lm"]] = np.nan
pos["CI"] = L.groupby("MatchID").CI.median().reindex(pos.index)
D = S[["MatchID", "Filter", "MeanCorrMag", "NumLC", "field"]].join(pos[["CI", "inG", "z", "lm"]], on="MatchID")
D.to_csv(out, index=False)
print(len(D), D.MatchID.nunique(), "sources;", int(pos.inG.sum()), "in G")
