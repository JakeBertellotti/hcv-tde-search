"""
Host-galaxy prior for TDEs and redshifts, from the 3D-HST v4.1.5 catalogues (CANDELS fields).

Match: nearest 3D-HST galaxy within 0.6" of the HCV position.
Weight (relative TDE odds, 1 = neutral):
  * UVJ class: green valley x3, quiescent x1.5, star-forming x1
    (TDE hosts are over-represented in green-valley / post-starburst galaxies:
     French+2016, Law-Smith+2017, Hammerstein+2021)
  * stellar mass: Gaussian in log M* centred on 10.1 dex, sigma 0.5 dex, normalised to 1 at the
    peak, floor 0.05 (TDE host masses cluster at 10^9.5-10^10.5; very massive hosts have black
    holes above the Hills mass and swallow stars whole)
Objects without a 3D-HST match get weight 1 and host_info = "none".
The redshift table merges 3D-HST z_best with the user's z_host where available.

usage: python host_prior.py NUCLEAR.csv HOSTS_3DHST.csv USER_OBJECTS.csv OUT_PRIOR.csv OUT_Z.csv
"""
import sys

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord

nuc_csv, h_csv, user_csv, out_prior, out_z = sys.argv[1:6]
nuc = pd.read_csv(nuc_csv)
h = pd.read_csv(h_csv)
user = pd.read_csv(user_csv)
c1 = SkyCoord(nuc["ra"].values * u.deg, nuc["dec"].values * u.deg)
c2 = SkyCoord(h["ra"].values * u.deg, h["dec"].values * u.deg)
idx, sep, _ = c1.match_to_catalog_sky(c2)
m = sep.arcsec <= 0.6
cols = ["z_best", "z_best_s", "z_spec", "lmass", "lssfr", "UV", "VJ", "uvj", "field", "FLUX_RADIUS"]
for c in cols:
    nuc[c] = np.where(m, h[c].values[idx], np.nan) if h[c].dtype != object else np.where(m, h[c].values[idx], None)
nuc["host_sep_arcsec"] = np.where(m, sep.arcsec, np.nan)
w_uvj = nuc["uvj"].map({"green": 3.0, "quiescent": 1.5, "starforming": 1.0}).fillna(1.0)
w_mass = np.where(np.isfinite(nuc["lmass"]), np.maximum(np.exp(-0.5 * ((nuc["lmass"] - 10.1) / 0.5) ** 2), 0.05), 1.0)
nuc["host_weight"] = w_uvj * w_mass
nuc["host_info"] = np.where(m, "3D-HST", "none")
nuc.to_csv(out_prior, index=False)

z = nuc[["MatchID"]].copy()
z["z"] = nuc["z_best"]
uz = user.set_index("match_id")["z_host"]
z["z"] = z["z"].fillna(z["MatchID"].map(uz))
extra = user[~user["match_id"].isin(z["MatchID"])][["match_id", "z_host"]].rename(columns={"match_id": "MatchID", "z_host": "z"})
pd.concat([z, extra]).to_csv(out_z, index=False)
print(f"{m.sum()} of {len(nuc)} matched to 3D-HST;", nuc.loc[m, "uvj"].value_counts().to_dict(),
      f"; z available for {z['z'].notna().sum()}")
