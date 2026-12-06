"""Apply the difference-image checks to the real robust-search candidates and combine with the measured efficiencies.
  confirmed : >= 2 difference images at >= 4 sigma (positive)
  nuclear   : median flare offset over those images <= R, R = 95th percentile of injected nuclear flares (sig >= 4)
Efficiency for true TDEs: confirmation 0.8 (pipeline recovery by injection, already used in the main bound for TDEs
with >= 2 points at >= 4 sigma) x the fraction of injected nuclear flare images within R.
usage: python analyse_offset.py CANDS.csv INJECT.csv STEP3.json OUT.json [metric, default flare_peak_r04_off_arcsec]"""
import glob, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from offset_measure import flare_offset, flare_peak_offset  # same measurement as for the injections
cands, injf, s3, out = sys.argv[1:5]
METRIC_FN = {"flare_off_arcsec": lambda p: flare_offset(p)[0], "flare_cen_off_arcsec": lambda p: flare_offset(p)[2],
             "flare_peak_off_arcsec": lambda p: flare_peak_offset(p),
             "flare_peak2_off_arcsec": lambda p: flare_peak_offset(p, smooth_arcsec=0.1),
             "flare_peak_r04_off_arcsec": lambda p: flare_peak_offset(p, rmax=0.4)}
metric = sys.argv[5] if len(sys.argv) > 5 else "flare_peak_r04_off_arcsec"
I = pd.read_csv(injf)
if "inj_off_arcsec" not in I: I["inj_off_arcsec"] = 0.0
I4 = I[(I.sig >= 4) & I[metric].notna()]; g = I4[I4.inj_off_arcsec == 0]
R = float(g[metric].quantile(0.95)); eff_off = float((g[metric] <= R).mean())
C = pd.read_csv(cands); C["rank"] = np.arange(1, len(C) + 1)
rows = []
for mid in C.MatchID:
    ph = [p for p in glob.glob(f"work_*/phot/{mid}.csv")]
    if not ph:
        rows.append(dict(MatchID=mid, processed=False)); continue
    P = pd.read_csv(ph[0]); hi = P[P.sig >= 4]
    offs = []
    for st in glob.glob(f"work_*/stamps/{mid}/*.fits"):
        sig = float(st.rsplit("_sig", 1)[1][:-5])
        if sig >= 4:
            fo, go, fc = flare_offset(st)
            offs.append(METRIC_FN[metric](st))
    med = float(np.nanmedian(offs)) if offs else np.nan
    rows.append(dict(MatchID=mid, processed=True, n_sig4=len(hi), confirmed=len(hi) >= 2, off_med=med,
                     nuclear=bool(len(hi) >= 2 and np.isfinite(med) and med <= R)))
D = C.merge(pd.DataFrame(rows), on="MatchID"); D.to_csv(out.replace(".json", "_per_candidate.csv"), index=False)
S = json.load(open(s3))["realistic"]
rej = {}
for lo, hi in ((0.15, 0.3), (0.3, 0.5), (0.5, 1.0)):
    o = I4[(I4.inj_off_arcsec >= lo) & (I4.inj_off_arcsec < hi)]
    rej[f"{lo}-{hi}"] = dict(n=len(o), frac_rejected=float((o[metric] > R).mean()) if len(o) else None)
    print(f"injected off-nuclear {lo}-{hi}\": {len(o)} images at sig>=4, rejected {rej[f'{lo}-{hi}']['frac_rejected']}")
res = {"offnuclear_rejection": rej, "metric": metric, "R_arcsec": R, "eff_offset": eff_off, "eff_confirm": 0.8, "n_inj_images": len(g)}
print(f"offset threshold R = {R:.3f}\" (95% of {len(g)} injected nuclear flare images); efficiency for TDEs 0.8 x {eff_off:.2f}")
for n in (50, 100, 200):
    d = D[(D["rank"] <= n) & D.processed]
    k = int(d.nuclear.sum()); kc = int(d.confirmed.sum())
    nskip = int(((D["rank"] <= n) & ~D.processed).sum()); k += nskip   # not processed (too many images): kept for inspection
    rec = S[f"V4_robust_all_sel{n}"] * 0.8 * eff_off
    res[f"top{n}"] = dict(processed=len(d), unprocessed_kept=nskip, confirmed=kc, confirmed_and_nuclear=k, N_tde_expected=rec,
                          recall_vs_hcv=rec / S["N_hcv_flagged"], recall_vs_detectable=rec / S["N_detectable"])
    print(f"top {n}: processed {len(d)} | confirmed in difference images {kc} | + nuclear {k}  -> left to inspect {k}; "
          f"expected TDEs {rec:.3f} = {rec / S['N_hcv_flagged']:.0%} of HCV-flagged, {rec / S['N_detectable']:.0%} of detectable")
json.dump(res, open(out, "w"), indent=1)
