"""Step 3 comparison (adds V4: robust template fit, peer-scatter errors, most deviant point dropped, >= 2 points at
>= 3 sigma; V4h on HCV-flagged sources, V4 on every galaxy nucleus).
Step 2 comparison. Recall on injected TDEs (relative to the HCV-flagged TDEs of the same run) for:
  V0 thesis | V1 thesis + fading-only | V2 template fit on HCV-flagged sources | V3 template fit on every galaxy nucleus.
V2/V3 thresholds are set on the REAL light curves (real_background2.csv) so that they select a fixed number of real
sources (7 = what V0 selects, also 10, 20, 50); the chi2red cut rejects sources whose best flare model still leaves
strong extra variability (ongoing/AGN-like).
usage: python analyse_step3.py PER_GALAXY.csv MC.csv.gz REAL.csv OUT.json"""
import json, sys
import numpy as np, pandas as pd
pg, mcf, realf, out = sys.argv[1:5]
R = pd.read_csv(pg).set_index("MatchID"); M = pd.read_csv(mcf); B = pd.read_csv(realf)
NMC = 200
z = R.z.values
fp = lambda zz: 0.056 * (1 + zz) ** 5.910 * np.exp(-1.814 * (1 + zz))
koch = (1 + z) ** -2.32; Kmax = (1 + z) ** 1.8 * (1 + 99 * fp(z)) / (1 + 99 * fp(0.0))
FM = {"falling": koch, "constant": np.ones_like(z), "realistic": Kmax * koch, "extreme": Kmax}
c = (R.rate * R.window_d / 365.25 / (1 + R.z)).values
res = {}


def thr_for(pool, nsel, cmax, col="dchi2", ccol="chi2red"):
    s = pool[pool[ccol] < cmax][col].sort_values(ascending=False)
    return s.iloc[nsel - 1] + 1e-9 if len(s) >= nsel else 0.0


for sname, f in FM.items():
    wg = pd.Series(c * f / NMC, index=R.index)
    M["w"] = M.MatchID.map(wg).fillna(0)
    n_hcv = float((c * f * R["p_hcv_z3.6"]).sum())
    n_det = float((c * f * R["p_any_2pt_4sig"]).sum())
    r = {"N_hcv_flagged": n_hcv, "N_detectable": n_det,
         "V0_thesis": float(M.w[M.v0].sum()), "V1_thesis+fading": float(M.w[M.v1].sum())}
    for nsel in (7, 10, 20, 50, 100, 200):
        best2 = best3 = (0, None)
        for cmax in (2, 3, 5, 10, 1e9):
            t2 = thr_for(B[B.hcv], nsel, cmax); t3 = thr_for(B, nsel, cmax)
            n2 = float(M.w[M.det & (M.dchi2 > t2) & (M.chi2red < cmax)].sum())
            n3 = float(M.w[(M.dchi2 > t3) & (M.chi2red < cmax)].sum())
            best2 = max(best2, (n2, cmax), key=lambda x: x[0]); best3 = max(best3, (n3, cmax), key=lambda x: x[0])
        b4 = b4h = (0, None)
        for cmax in (2, 3, 5, 10, 1e9):
            P = B[B.nsup >= 2]; Mm = M[M.nsup >= 2]
            t4 = thr_for(P, nsel, cmax, "dchi2r", "chi2redr"); t4h = thr_for(P[P.hcv], nsel, cmax, "dchi2r", "chi2redr")
            n4 = float(Mm.w[(Mm.dchi2r > t4) & (Mm.chi2redr < cmax)].sum())
            n4h = float(Mm.w[Mm.det & (Mm.dchi2r > t4h) & (Mm.chi2redr < cmax)].sum())
            b4 = max(b4, (n4, cmax), key=lambda x: x[0]); b4h = max(b4h, (n4h, cmax), key=lambda x: x[0])
        r[f"V4h_robust_hcv_sel{nsel}"] = b4h[0]; r[f"V4h_cmax_sel{nsel}"] = b4h[1]
        r[f"V4_robust_all_sel{nsel}"] = b4[0]; r[f"V4_cmax_sel{nsel}"] = b4[1]
        r[f"V2_fit_hcv_sel{nsel}"] = best2[0]; r[f"V2_cmax_sel{nsel}"] = best2[1]
        r[f"V3_fit_all_sel{nsel}"] = best3[0]; r[f"V3_cmax_sel{nsel}"] = best3[1]
    res[sname] = r
    print(f"\n{sname}: HCV-flagged {n_hcv:.3f}, detectable {n_det:.3f}")
    for k, v in r.items():
        if k.startswith("V") and "cmax" not in k:
            print(f"   {k:22s} {v:.3f}  = {v / n_hcv:6.0%} of HCV-flagged, {v / n_det:5.0%} of detectable")
json.dump(res, open(out, "w"), indent=1)
