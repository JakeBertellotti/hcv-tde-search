"""Step 6 analysis: thresholds from the COMPLETE real search (no sampling weights) in fields <= 3x the densest CANDELS
field (CANDELS galaxy nuclei from real_background3.csv + every other HCV source there), recall from the step-5
injections (CANDELS MC + whole-HCV HT-sample MC). Writes ranked candidate lists for inspection.
Env BMIN (deg): drop every source (real and injected) with |Galactic b| < BMIN (default 0 = no cut).
usage: python analyse_full.py RUN_DIR REAL_FULL.csv [REAL_FULL2.csv ...] -- OUT_PREFIX"""
import glob, json, os, sys
import numpy as np, pandas as pd
a = sys.argv[1:]; rd = a[0]; i = a.index("--"); reals = a[1:i]; outp = a[i + 1]
NMC = 200; CMAX = 87.0; CI_CUT = 1.04; base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
S = pd.read_pickle(f"{rd}/../summary_all.pkl")[["MatchID", "GroupID", "RA", "Dec"]].drop_duplicates("MatchID").set_index("MatchID")
Dn = pd.read_csv(f"{rd}/group_density.csv", index_col=0).dens_mean
inscope = S.GroupID.map(Dn) <= 3 * CMAX
import os
from astropy.coordinates import SkyCoord
import astropy.units as u
BMIN = float(os.environ.get("BMIN", 0))
absb = pd.Series(np.abs(SkyCoord(S.RA.values * u.deg, S.Dec.values * u.deg).galactic.b.deg), index=S.index)
inscope &= absb >= BMIN
Bc = pd.read_csv(f"{base}/runs/real_background3.csv"); cand = set(Bc.MatchID)
print(f"BMIN = {BMIN} deg; CANDELS nuclei with |b| < BMIN: {int((Bc.MatchID.map(absb) < BMIN).sum())}")
Br = pd.concat([pd.read_csv(f) for f in reals]).drop_duplicates("MatchID")
Br = Br[Br.MatchID.map(inscope).fillna(False).astype(bool) & ~Br.MatchID.isin(cand)]
BG = pd.concat([Bc.assign(CI=np.inf, src="candels_nucleus"), Br.assign(src="hcv")], ignore_index=True)
print(f"real sources searched in scope: CANDELS nuclei {len(Bc)}, other {len(Br)} (= {len(BG)} total); nsup>=2: {(BG.nsup >= 2).sum()}")
# injections (as analyse_whole.py)
R = pd.read_csv(f"{base}/runs/candels_v3_per_galaxy.csv").set_index("MatchID"); Mc = pd.read_csv(f"{base}/runs/candels_v3_mc.csv.gz")
z = R.z.values; fp = lambda zz: 0.056 * (1 + zz) ** 5.910 * np.exp(-1.814 * (1 + zz))
koch = (1 + z) ** -2.32; Kmax = (1 + z) ** 1.8 * (1 + 99 * fp(z)) / (1 + 99 * fp(0.0))
FM = {"falling": koch, "constant": np.ones_like(z), "realistic": Kmax * koch, "extreme": Kmax}
WCOL = {"falling": "kochanek", "constant": "none", "realistic": "karmen_full_max", "extreme": "karmen_galaxy_max"}
c = (R.rate * R.window_d / 365.25 / (1 + R.z)).values
T = pd.read_csv(f"{rd}/targets_all.csv").set_index("MatchID"); T = T[T.index.map(inscope).fillna(False).astype(bool)]
P = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{base}/runs/whole/w[0-3]_per_source.csv"))]).set_index("MatchID")
Mw = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{base}/runs/whole/w[0-3]_mc.csv.gz"))])
P = P[P.index.isin(T.index)]; Mw = Mw[Mw.MatchID.isin(T.index)]
Mw["wt"] = Mw.MatchID.map(T.wt); Mw["CI"] = Mw.MatchID.map(P.CI)
NS = (10, 20, 50, 100, 200, 500, 1000)
res = {}; sel_out = {}
for sname, f in FM.items():
    wc = pd.Series(c * f / NMC, index=R.index)
    INJ = pd.concat([pd.DataFrame({"det": Mc.det, "dchi2r": Mc.dchi2r, "chi2redr": Mc.chi2redr, "nsup": Mc.nsup,
                                   "w": Mc.MatchID.map(wc).fillna(0), "CI": np.inf}),
                     pd.DataFrame({"det": Mw.det, "dchi2r": Mw.dchi2r, "chi2redr": Mw.chi2redr, "nsup": Mw.nsup,
                                   "w": Mw[f"w_{WCOL[sname]}"] * Mw.wt, "CI": Mw.CI})], ignore_index=True)
    n_hcv = float((c * f * R["p_hcv_z3.6"]).sum() + (P[f"hcv_{WCOL[sname]}_z3.6"] * T.wt.reindex(P.index)).sum())
    n_det = float((c * f * R["p_any_2pt_4sig"]).sum() + (P[f"any2_{WCOL[sname]}"] * T.wt.reindex(P.index)).sum())
    r = {"N_hcv_flagged": n_hcv, "N_detectable": n_det}
    for variant, cimin in (("all", -np.inf), ("ext", CI_CUT)):
        inj = INJ[(INJ.nsup >= 2) & (INJ.CI >= cimin)]; bg = BG[(BG.nsup >= 2) & (BG.CI >= cimin)]
        for flag in ("all", "hcv"):
            for N in NS:
                best = (0.0, None, None)
                for cmax in (2, 3, 5, 10, 1e9):
                    b = bg[bg.chi2redr < cmax]
                    b = b[b.hcv] if flag == "hcv" else b
                    t = b.dchi2r.nlargest(N).iloc[-1] - 1e-9 if len(b) >= N else -np.inf   # fewer than N: take all
                    s = (inj.dchi2r > t) & (inj.chi2redr < cmax)
                    s = s & inj.det if flag == "hcv" else s
                    best = max(best, (float(inj.w[s].sum()), cmax, float(t)), key=lambda x: x[0])
                r[f"{variant}_{flag}_N{N}"] = dict(N_tde=best[0], cmax=best[1], dchi2r_thr=best[2], frac_hcv=best[0] / n_hcv,
                                                   frac_det=best[0] / n_det)
                if sname == "realistic" and best[1] is not None:
                    b = bg[(bg.chi2redr < best[1]) & (bg.dchi2r > best[2])]
                    sel_out[f"{variant}_{flag}_N{N}"] = (b[b.hcv] if flag == "hcv" else b)
    res[sname] = r
    print(f"\n{sname}: HCV-flagged {n_hcv:.3f}, detectable {n_det:.3f}")
    for variant in ("all", "ext"):
        for flag in ("all", "hcv"):
            print(f"  {variant:3s} {'every source' if flag == 'all' else 'HCV-flagged '}: " + " | ".join(
                f"N={N}: {r[f'{variant}_{flag}_N{N}']['N_tde']:.2f}" for N in NS))
json.dump(res, open(f"{outp}.json", "w"), indent=1, default=float)
for k in ("ext_all_N200", "ext_all_N500", "ext_hcv_N20", "all_hcv_N20"):
    if k in sel_out:
        d = sel_out[k].sort_values("dchi2r", ascending=False).copy()
        d = d.join(S[["RA", "Dec", "GroupID"]], on="MatchID")
        d.insert(0, "rank", np.arange(1, len(d) + 1)); d.to_csv(f"{outp}_candidates_{k}.csv", index=False)
        print(k, len(d), "candidates written")
