"""Step 5: whole-HCV recall of the robust search (V4 all sources; V4h HCV-flagged only) vs number of real sources
to inspect. Pools:
  CANDELS: galaxy nuclei (step 3: candels_v3 per-galaxy + MC, real_background3.csv), weight 1;
  rest of HCV: the 43k HT sample of tde_yield_transfer_search.py, weight wt = 1/inclusion probability, restricted to
  fields <= 3x the densest CANDELS field (as the main whole-HCV bound; CMAX = 87 per arcmin^2).
Thresholds on dchi2r (with nsup >= 2 and chi2redr < cmax, best cmax of {2,3,5,10,none}) are set so that the
weighted number of REAL sources selected equals N. Expected TDEs are central values (no 1/0.84 transfer factor).
Variant 'ext': non-CANDELS sources restricted to CI >= CI_cut (extended), CI_cut = 5th weighted percentile of the
CI of sources hosting injected TDEs that pass >= 2 points at >= 4 sigma (realistic scenario).
usage: python analyse_whole.py RUN_DIR WHOLE_PREFIX_GLOB OUT.json"""
import glob, json, sys
import numpy as np, pandas as pd
rd, pref, out = sys.argv[1:4]
NMC = 200; CMAX = 87.0
# ---- CANDELS --------------------------------------------------------------------------------------
R = pd.read_csv("runs/candels_v3_per_galaxy.csv").set_index("MatchID")
Mc = pd.read_csv("runs/candels_v3_mc.csv.gz"); Bc = pd.read_csv("runs/real_background3.csv")
z = R.z.values
fp = lambda zz: 0.056 * (1 + zz) ** 5.910 * np.exp(-1.814 * (1 + zz))
koch = (1 + z) ** -2.32; Kmax = (1 + z) ** 1.8 * (1 + 99 * fp(z)) / (1 + 99 * fp(0.0))
FM = {"falling": koch, "constant": np.ones_like(z), "realistic": Kmax * koch, "extreme": Kmax}
WCOL = {"falling": "kochanek", "constant": "none", "realistic": "karmen_full_max", "extreme": "karmen_galaxy_max"}
c = (R.rate * R.window_d / 365.25 / (1 + R.z)).values
# ---- rest of HCV --------------------------------------------------------------------------------
T = pd.read_csv(f"{rd}/targets_all.csv").set_index("MatchID")
S = pd.read_pickle(f"{rd}/../summary_all.pkl")[["MatchID", "GroupID"]].drop_duplicates("MatchID").set_index("MatchID").GroupID
Dn = pd.read_csv(f"{rd}/group_density.csv", index_col=0).dens_mean
keep = S.reindex(T.index).map(Dn) <= 3 * CMAX
T = T[keep.values]
P = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{pref}_per_source.csv"))]).set_index("MatchID")
Mw = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{pref}_mc.csv.gz"))])
Bw = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{pref}_real.csv"))])
P = P[P.index.isin(T.index)]; Mw = Mw[Mw.MatchID.isin(T.index)]; Bw = Bw[Bw.MatchID.isin(T.index)]
Mw["wt"] = Mw.MatchID.map(T.wt); Bw["wt"] = Bw.MatchID.map(T.wt); Mw["CI"] = Mw.MatchID.map(P.CI)
print(f"non-CANDELS sample: {len(Bw)} sources with curves (= {Bw.wt.sum():.0f} weighted) in fields <= 3x CANDELS density")
res = {}
NS = (10, 20, 50, 100, 200, 500, 1000, 2000, 5000)
for sname, f in FM.items():
    wc = pd.Series(c * f / NMC, index=R.index)
    A = pd.DataFrame({"det": Mc.det, "dchi2r": Mc.dchi2r, "chi2redr": Mc.chi2redr, "nsup": Mc.nsup,
                      "w": Mc.MatchID.map(wc).fillna(0), "CI": np.inf, "src": "candels"})
    Bm = pd.DataFrame({"det": Mw.det, "dchi2r": Mw.dchi2r, "chi2redr": Mw.chi2redr, "nsup": Mw.nsup,
                       "w": Mw[f"w_{WCOL[sname]}"] * Mw.wt, "CI": Mw.CI, "src": "rest"})
    INJ = pd.concat([A, Bm], ignore_index=True)
    BG = pd.concat([pd.DataFrame({"hcv": Bc.hcv, "dchi2r": Bc.dchi2r, "chi2redr": Bc.chi2redr, "nsup": Bc.nsup, "w": 1.0, "CI": np.inf}),
                    pd.DataFrame({"hcv": Bw.hcv, "dchi2r": Bw.dchi2r, "chi2redr": Bw.chi2redr, "nsup": Bw.nsup, "w": Bw.wt, "CI": Bw.CI})],
                   ignore_index=True)
    col = WCOL[sname].replace("_max", "_max") 
    n_hcv = float((c * f * R["p_hcv_z3.6"]).sum() + (P[f"hcv_{WCOL[sname]}_z3.6"] * T.wt.reindex(P.index)).sum())
    n_det = float((c * f * R["p_any_2pt_4sig"]).sum() + (P[f"any2_{WCOL[sname]}"] * T.wt.reindex(P.index)).sum())
    n_hcv_c = float((c * f * R["p_hcv_z3.6"]).sum())
    r = {"N_hcv_flagged": n_hcv, "N_detectable": n_det, "N_hcv_flagged_candels": n_hcv_c}
    # extended-source cut (rest of HCV only)
    m2 = Bm[Bm.nsup >= 2]; o = np.argsort(m2.CI.values); cw = np.cumsum(m2.w.values[o]) / m2.w.sum()
    ci_cut = float(m2.CI.values[o][np.searchsorted(cw, 0.05)]); r["CI_cut"] = ci_cut
    for variant, cimin in (("all", -np.inf), ("ext", ci_cut)):
        inj = INJ[(INJ.nsup >= 2) & (INJ.CI >= cimin)]; bg = BG[(BG.nsup >= 2) & (BG.CI >= cimin)]
        r[f"{variant}_bg_nsup2_weighted"] = float(bg.w.sum())
        for flag in ("all", "hcv"):
            for N in NS:
                best = (0.0, None, None)
                for cmax in (2, 3, 5, 10, 1e9):
                    b = bg[bg.chi2redr < cmax]
                    if flag == "hcv":
                        b = b[b.hcv]
                    b = b.sort_values("dchi2r", ascending=False)
                    cw = b.w.cumsum().values
                    if len(b) == 0:
                        continue
                    k = np.searchsorted(cw, N)          # first index where weighted count reaches N
                    thr = b.dchi2r.values[min(k, len(b) - 1)] if cw[-1] >= N else -np.inf
                    sel = (inj.dchi2r > thr) & (inj.chi2redr < cmax)
                    if flag == "hcv":
                        sel &= inj.det
                    best = max(best, (float(inj.w[sel].sum()), cmax, float(thr)), key=lambda x: x[0])
                r[f"{variant}_{flag}_N{N}"] = dict(N_tde=best[0], cmax=best[1], dchi2r_thr=best[2],
                                                   frac_hcv=best[0] / n_hcv, frac_det=best[0] / n_det)
    res[sname] = r
    print(f"\n{sname}: HCV-flagged {n_hcv:.3f} (CANDELS {n_hcv_c:.3f}), detectable {n_det:.3f}, CI cut {ci_cut:.2f}")
    for variant in ("all", "ext"):
        for flag in ("all", "hcv"):
            print(f"  {variant:3s} sources, {'every source' if flag == 'all' else 'HCV-flagged'}: " + " | ".join(
                f"N={N}: {r[f'{variant}_{flag}_N{N}']['N_tde']:.2f} ({r[f'{variant}_{flag}_N{N}']['frac_hcv']:.0%})" for N in NS))
json.dump(res, open(out, "w"), indent=1, default=float)
