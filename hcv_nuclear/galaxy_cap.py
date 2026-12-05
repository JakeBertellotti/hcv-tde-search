"""Whole-HCV bound with a per-field cap on the number of galaxy nuclei.
A foreground star field can hide background galaxies but not add them, so no HCV field (GroupID) holds more
HCV-tested galaxy nuclei than  area x rho_max, rho_max = 99th percentile, over 1-arcmin cells, of the surface
density of monitored CANDELS galaxies (inG). Area = occupied 10" cells of all HCV sources in the field.
Per source i (HT weight w_i): f_i = P(galaxy) from the transfer, y_i = its contribution (transfer + WFPC2
allowance), r_i = y_i / f_i = contribution if it is a galaxy.
  central(field) = sum w y * min(1, N_max / sum w f)
  bound(field)   = sum w y                         if sum w f <= N_max
                 = max over <= N_max galaxy slots of sum r (greedy by r)   otherwise
central uses the median CANDELS density for the cap, bounds the 99th percentile.
usage: python galaxy_cap.py RUN_DIR CANDELS_SUMMARY.pkl DONORS.csv SUMMARY_ALL.pkl OUT.json"""
import json, sys
import numpy as np, pandas as pd
rd, scand, dons, sall, out = sys.argv[1:6]
R = pd.read_csv(f"{rd}/whole2_per_source.csv")
T = pd.read_csv(f"{rd}/targets_all.csv").set_index("MatchID")
W2 = pd.read_csv(f"{rd}/wfpc2_allow.csv").set_index("MatchID")
S = pd.read_pickle(sall)[["MatchID", "GroupID", "RA", "Dec"]].drop_duplicates("MatchID")
gid = S.set_index("MatchID").GroupID
# --- areas of every field (occupied 10" cells) ---------------------------------------------------
c10 = 10 / 3600
S["cx"] = np.floor(S.RA * np.cos(np.radians(S.Dec)) / c10).astype(np.int64); S["cy"] = np.floor(S.Dec / c10).astype(np.int64)
area = S.groupby("GroupID").apply(lambda x: x[["cx", "cy"]].drop_duplicates().shape[0] * (10 / 60) ** 2)
# --- CANDELS galaxy surface density, 99th percentile over 1' cells ------------------------------
C = pd.read_pickle(scand).drop_duplicates("MatchID")
D = pd.read_csv(dons).drop_duplicates("MatchID").set_index("MatchID")
C = C.join(D[["inG"]], on="MatchID")
c1 = 1 / 60
C["X"] = np.floor(C.RA * np.cos(np.radians(C.Dec)) / c1).astype(np.int64); C["Y"] = np.floor(C.Dec / c1).astype(np.int64)
C["x"] = np.floor(C.RA * np.cos(np.radians(C.Dec)) / c10).astype(np.int64); C["y"] = np.floor(C.Dec / c10).astype(np.int64)
cells = C.groupby(["X", "Y"]).agg(nG=("inG", "sum"), occ=("x", lambda s: 0))
occ = C.groupby(["X", "Y"]).apply(lambda x: x[["x", "y"]].drop_duplicates().shape[0])
full = occ >= 30                                   # cells at least 30/36 covered by sources
rho = (cells.nG[full] / (occ[full] * (10 / 60) ** 2))
rho_max = float(np.percentile(rho, 99))
print(f"CANDELS galaxy density per arcmin^2: median {rho.median():.1f}, 99th pct {rho_max:.1f} ({full.sum()} cells)")
# --- per-source contributions --------------------------------------------------------------------
R = R.set_index("MatchID")
R["w"] = T.wt.reindex(R.index); R["pi"] = T.pi.reindex(R.index); R["GroupID"] = gid.reindex(R.index)
SC = {"kochanek": ("kochanek", "kochanek"), "none": ("none", "none"),
      "karmen_full": ("karmen_full", "karmen_full_max"), "karmen_galaxy": ("karmen_galaxy", "karmen_galaxy_max")}
# WFPC2-only sources (not in R) enter with f from their donor draw and y = allowance
extra = W2[~W2.index.isin(R.index)].copy()
extra["w"] = T.wt.reindex(extra.index); extra["pi"] = 1 / extra.w; extra["GroupID"] = gid.reindex(extra.index)
extra["f_inG"] = extra.f_inG
res = {"rho_max": rho_max, "rho_median": float(rho.median())}
F = 1 / 0.935 / 0.888 * 1.05 * 1.055 * 4.0 / 3.2
TR = 1 / 0.84
for s, (c, m) in SC.items():
    a = W2[f"allow_{m if s.startswith('karmen') else s}"] * 1.25
    yc = R[f"hcv_{c}_z3.6"]
    yb = R[f"hcv_{m}_z3.0"] * F * TR + a.reindex(R.index).fillna(0)
    Y = pd.concat([pd.DataFrame({"w": R.w, "pi": R.pi, "g": R.GroupID, "f": R.f_inG, "yc": yc, "yb": yb}),
                   pd.DataFrame({"w": extra.w, "pi": extra.pi, "g": extra.GroupID, "f": extra.f_inG, "yc": 0.0,
                                 "yb": a.reindex(extra.index)})])
    cen = bnd = bprop = 0.0; var = 0.0; nbind = 0; raw_c = raw_b = 0.0; per = {}
    for g, x in Y.groupby("g"):
        Nmax = area.get(g, 0) * rho_max
        EG = (x.w * x.f).sum()
        sc = min(1.0, Nmax / EG) if EG > 0 else 1.0
        scm = min(1.0, area.get(g, 0) * res["rho_median"] / EG) if EG > 0 else 1.0   # central: typical density
        cen += (x.w * x.yc).sum() * scm
        var += (((1 - x.pi) / x.pi ** 2) * x.yc ** 2).sum() * scm ** 2
        raw_c += (x.w * x.yc).sum(); raw_b += (x.w * x.yb).sum()
        bprop += (x.w * x.yb).sum() * sc
        per[int(g)] = ((x.w * x.yc).sum() * scm, (x.w * x.yb).sum() * sc, sc, Nmax, EG)
        if EG <= Nmax:
            bnd += (x.w * x.yb).sum()
        else:
            nbind += 1
            z = x[x.f > 0].assign(r=lambda d: d.yb / d.f).sort_values("r", ascending=False)
            cum = z.w.cumsum(); take = np.clip(Nmax - (cum - z.w), 0, z.w)
            bnd += (take * z.r).sum()
    res[s] = {"central_noncandels": cen, "se": float(np.sqrt(var)), "bound_noncandels": bnd,
              "bound_prop_noncandels": bprop, "raw_central": raw_c, "raw_bound": raw_b, "fields_capped": nbind}
    print(s, {k: round(v, 3) for k, v in res[s].items()})
    pd.DataFrame(per, index=["central", "bound_prop", "scale", "Nmax", "E_gal"]).T.join(area.rename("area_arcmin2")).sort_values("bound_prop", ascending=False).to_csv(out.replace(".json", f"_fields_{s}.csv"))
json.dump(res, open(out, "w"), indent=1)
