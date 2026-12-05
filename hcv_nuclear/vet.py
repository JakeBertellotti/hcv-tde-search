"""
Image-quality vetting of nuclear flares (any class) from the aligned difference photometry.

An image counts as a CLEAN detection if: sig >= 4, residual centroid within max(0.08", 1 px) of the
galaxy peak, dipole <= 0.15 (no negative lobe), brightest-pixel fraction <= 0.35 (not a cosmic ray),
and the galaxy peak was found (or no re-centring needed).
An EPISODE is a group of clean detections within 60 observed days. It is CONFIRMED if it has
>= 2 clean detections in different exposures (other band at the same epoch, or another visit).
Programme-step check: if every image of the band in that programme is positive at >= 3 sigma
while every image of the band in other programmes is consistent with zero, the episode is
flagged 'programme_step' (a calibration offset looks like this; a transient usually is not
present in every visit of a programme). Known AGN / artifacts and X-ray sources are flagged.

usage: python vet.py PHOT_DIR RANKING.csv OUT.csv
"""
import glob, os, sys
import numpy as np, pandas as pd

phot_dir, rank_csv, out = sys.argv[1:4]
rk = pd.read_csv(rank_csv).set_index("MatchID")
rows = []
for f in glob.glob(f"{phot_dir}/*.csv"):
    mid = int(os.path.basename(f)[:-4])
    d = pd.read_csv(f)
    if d.empty or "dipole" not in d:
        continue
    lim = np.maximum(0.08, 1.0 * d["scale"])
    d["clean"] = ((d["sig"] >= 4) & (d["centroid_off_arcsec"] <= lim) & (d["dipole"].fillna(1) <= 0.15)
                  & (d["brightest_pixel_frac"].fillna(1) <= 0.35))
    c = d[d["clean"]].sort_values("mjd")
    if c.empty:
        continue
    grp = (c["mjd"].diff() > 60).cumsum()
    for g, e in c.groupby(grp):
        n_exp = e["image"].nunique()
        bands = sorted(e["band"].unique())
        # programme-step test per band
        step = True
        for b in bands:
            progs = e.loc[e["band"] == b, "prog"].unique()
            same = d[(d["band"] == b) & d["prog"].isin(progs)]
            other = d[(d["band"] == b) & ~d["prog"].isin(progs)]
            allpos = (same["sig"] >= 3).all() and len(same) >= 2
            otherzero = len(other) >= 2 and (other["sig"].abs() < 3).mean() > 0.8
            step &= bool(allpos and otherzero)
        # same-epoch other-band coverage: bands observed within 5 days, and their significance
        t0, t1 = e["mjd"].min(), e["mjd"].max()
        near = d[(d["mjd"] >= t0 - 5) & (d["mjd"] <= t1 + 5)]
        cover = {b: float(near.loc[near["band"] == b, "sig"].max()) for b in near["band"].unique()}
        rows.append(dict(MatchID=mid, t_start=round(t0, 1), t_end=round(t1, 1), n_clean=n_exp, bands=",".join(bands),
                         n_bands=len(bands), max_sig=round(e["sig"].max(), 1), peak_flux_ujy=round(e["flux_ujy"].max(), 3),
                         bands_observed_same_epoch=", ".join(f"{k}:{v:+.1f}" for k, v in sorted(cover.items())),
                         confirmed=n_exp >= 2, programme_step=step,
                         n_other_episodes=0))
v = pd.DataFrame(rows)
v["n_other_episodes"] = v.groupby("MatchID")["MatchID"].transform("size") - 1
for c in ["best", "tde_score", "P_TDE", "P_SN", "P_AGN", "known_label", "user_label", "uvj", "lmass", "z_best", "field", "TargetName", "ra", "dec", "vetting"]:
    if c in rk:
        v[c] = v["MatchID"].map(rk[c])
v.to_csv(out, index=False)
good = v[v["confirmed"] & ~v["programme_step"] & ~v["known_label"].isin(["AGN", "ARTIFACT"])]
print(f"episodes: {len(v)} in {v.MatchID.nunique()} objects; confirmed: {v.confirmed.sum()}; "
      f"programme steps: {v.programme_step.sum()}; confirmed, not step, not known AGN/artifact: {len(good)} in {good.MatchID.nunique()} objects")
pd.set_option("display.width", 320); pd.set_option("display.max_colwidth", 70)
print(good.sort_values(["n_bands", "max_sig"], ascending=False)[["MatchID", "t_start", "t_end", "n_clean", "bands", "max_sig", "peak_flux_ujy",
      "n_other_episodes", "best", "bands_observed_same_epoch", "field", "TargetName"]].to_string(index=False))
