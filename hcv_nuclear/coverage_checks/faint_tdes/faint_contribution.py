"""Contribution of TDEs fainter than 10^42.3 erg/s (below Yao+2023's measured range), relative to the main calculation.
The Yao+2023 eq. 16 LF is extrapolated with its own faint-end slope; the per-galaxy rate 3.2e-5 is taken to refer to
10^42.3-10^44.7 (the range used in the main calculation), so a bin b adds  w_b = int_b phi / int_{42.3}^{44.7} phi  times
its detection probability. Separate check: does not change the main results."""
import os
import json, sys
import numpy as np, pandas as pd
lg = np.linspace(39.3, 44.7, 54001)
phi = 1 / ((10 ** (lg - 43.13)) ** 0.26 + (10 ** (lg - 43.13)) ** 2.58)
I = lambda a, b: np.trapezoid(phi[(lg >= a) & (lg <= b)], lg[(lg >= a) & (lg <= b)])
norm = I(42.3, 44.7)
bins = np.arange(39.3, 42.3 - 1e-9, 0.5)
w = {f"{b:.1f}": I(b, b + 0.5) / norm for b in bins}
fp = lambda z: 0.056 * (1 + z) ** 5.910 * np.exp(-1.814 * (1 + z))
out = {"lf_weight_per_bin": w}
# CANDELS
# CANDELS work folder and whole-HCV run folder (see hcv_nuclear/pipeline/run_bound.sh)
CWD = os.environ.get("CANDELS_WD", "../../work/candels"); RUN = os.environ.get("HCV_RUN", "../../work/hcvall/run")
F = pd.read_csv("runs/candels_faint_per_galaxy.csv"); M = pd.read_csv(CWD + "/yield6_per_galaxy.csv")
for D in (F, M):
    z = D.z.values; koch = (1 + z) ** -2.32; K = (1 + z) ** 1.8 * (1 + 99 * fp(z)) / (1 + 99 * fp(0.0))
    D["c"] = D.rate * D.window_d / 365.25 / (1 + D.z)
    D["fm_none"], D["fm_kochanek"], D["fm_karmen_full"], D["fm_karmen_galaxy"] = 1.0, koch, K * koch, K
for s in ["kochanek", "none", "karmen_full", "karmen_galaxy"]:
    main = (M.c * M[f"fm_{s}"] * M["p_hcv_z3.0"]).sum()
    per = {b: float((F.c * F[f"fm_{s}"] * F[f"p_hcv_z3.0_lb{b}"]).sum() * w[b]) for b in w}
    out[f"candels_{s}"] = {"main_z3.0": float(main), "faint_per_bin": per, "faint_total": sum(per.values()),
                           "ratio": sum(per.values()) / main}
# whole HCV, 3x cut, HT-weighted
W = pd.read_csv("runs/whole_faint_per_source.csv").set_index("MatchID")
W3 = pd.read_csv(RUN + "/whole3_per_source.csv").set_index("MatchID")
T = pd.read_csv(RUN + "/targets_all.csv").set_index("MatchID")
S = pd.read_pickle(RUN + "/../summary_all.pkl")[["MatchID", "GroupID"]].drop_duplicates("MatchID").set_index("MatchID").GroupID
Dn = pd.read_csv(RUN + "/group_density.csv", index_col=0).dens_mean
ids = T.index[(S.reindex(T.index).map(Dn) <= 3 * 87.0).values]
for s, m in [("kochanek", "kochanek"), ("none", "none"), ("karmen_full", "karmen_full_max"), ("karmen_galaxy", "karmen_galaxy_max")]:
    main = (T.wt[ids] * W3[f"hcv_{m}_z3.0"].reindex(ids).fillna(0)).sum()
    per = {b: float((T.wt[ids] * W[f"hcv_{m}_z3.0_lb{b}"].reindex(ids).fillna(0)).sum() * w[b]) for b in w}
    out[f"whole_{s}"] = {"main_z3.0": float(main), "faint_per_bin": per, "faint_total": sum(per.values()),
                         "ratio": sum(per.values()) / main}
json.dump(out, open("faint_contribution.json", "w"), indent=1)
print("LF weight per 0.5 dex bin (relative to 42.3-44.7):", {k: round(v, 3) for k, v in w.items()})
for k, v in out.items():
    if k.startswith(("candels_", "whole_")):
        print(f"{k:22s} main {v['main_z3.0']:.4f}  faint {v['faint_total']:.4f}  ratio {100*v['ratio']:.2f}%  per bin:",
              {b: round(x, 5) for b, x in v["faint_per_bin"].items()})

# ---- excess over the no-TDE floor --------------------------------------------------------------
# Some galaxies are flagged by the HCV rule with or without a TDE (intrinsically variable nuclei). At 10^39.3-39.8 erg/s a
# TDE cannot change a light curve at these distances, so p in the faintest bin is that floor (per source). A faint TDE is
# only "flagged because of the TDE" through the excess p_b - p_floor. (The main calculation keeps the floor, which only
# raises it.)
fl = "39.3"
for s in ["kochanek", "none", "karmen_full", "karmen_galaxy"]:
    pf = F[f"p_hcv_z3.0_lb{fl}"]
    exc = {b: float((F.c * F[f"fm_{s}"] * (F[f"p_hcv_z3.0_lb{b}"] - pf)).sum() * w[b]) for b in w}
    floor_main = float((F.c * F[f"fm_{s}"] * pf).sum())
    out[f"candels_{s}"].update(excess_per_bin=exc, excess_total=sum(exc.values()), floor_in_main=floor_main,
                               excess_ratio=sum(exc.values()) / out[f"candels_{s}"]["main_z3.0"])
for s, m in [("kochanek", "kochanek"), ("none", "none"), ("karmen_full", "karmen_full_max"), ("karmen_galaxy", "karmen_galaxy_max")]:
    pf = W[f"hcv_{m}_z3.0_lb{fl}"].reindex(ids).fillna(0)
    exc = {b: float((T.wt[ids] * (W[f"hcv_{m}_z3.0_lb{b}"].reindex(ids).fillna(0) - pf)).sum() * w[b]) for b in w}
    out[f"whole_{s}"].update(excess_per_bin=exc, excess_total=sum(exc.values()), floor_in_main=float((T.wt[ids] * pf).sum()),
                             excess_ratio=sum(exc.values()) / out[f"whole_{s}"]["main_z3.0"])
json.dump(out, open("faint_contribution.json", "w"), indent=1)
print("\nexcess over the no-TDE floor:")
for k, v in out.items():
    if k.startswith(("candels_", "whole_")):
        print(f"{k:22s} main {v['main_z3.0']:.4f} (of which floor {v['floor_in_main']:.4f})  faint excess {v['excess_total']:.4f} "
              f"= {100*v['excess_ratio']:.1f}% of main;  per bin:", {b: round(x, 4) for b, x in v["excess_per_bin"].items()})
