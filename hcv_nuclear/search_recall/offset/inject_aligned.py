"""Injection test for the nuclear-offset cut, done in diffphot's own measurement frame.
For each kept source and trial: pick one random visit, add a Gaussian point source (flux log-flat 0.02-3 uJy) to
every filter of that visit inside diffphot_inj.py (after alignment and galaxy re-centring), either at the nucleus
(half the trials) or offset by 0.15-1.0" at a random PA (SN-like). Records the measured sig and the offset metrics.
(inject_offset.py injected into the raw cutouts at the per-image light peak within 0.5"; diffphot re-centres on the
median-stack peak within 0.8", so those fakes often fell outside the 0.15" aperture.)
usage: python inject_aligned.py KEEP_DIR WORKDIR N_TRIALS OUT.csv"""
import glob, json, os, shutil, subprocess, sys
import numpy as np, pandas as pd
from offset_measure import flare_offset, flare_peak_offset
keep, work, ntr, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(5)
ids = sorted(int(os.path.basename(d)) for d in glob.glob(f"{keep}/*") if os.path.isdir(d))
rows = []
for t in range(ntr):
    for mid in ids:
        src = f"{keep}/{mid}"; tdir = f"{work}/t{t}_{mid}"
        shutil.rmtree(tdir, ignore_errors=True)
        files = sorted(glob.glob(f"{src}/*.fits"))
        visits = sorted({os.path.basename(f).rsplit("_", 3)[0] for f in files})
        v = visits[rng.integers(len(visits))]
        flux = float(10 ** rng.uniform(np.log10(0.02), np.log10(3.0)))
        ioff = 0.0 if rng.random() < 0.5 else float(rng.uniform(0.15, 1.0)); pa = float(rng.uniform(0, 2 * np.pi))
        inj = [os.path.basename(f)[:-5] for f in files if os.path.basename(f).rsplit("_", 3)[0] == v]
        spec = {im: [flux, ioff * np.cos(pa), ioff * np.sin(pa)] for im in inj}
        r = subprocess.run([sys.executable, f"{HERE}/diffphot_inj.py", f"{src}/detailed.csv", keep, f"{tdir}", str(mid)],
                           capture_output=True, text=True,
                           env=dict(os.environ, DIFFPHOT_NO_PNG="1", DIFFPHOT_SAVE_FITS="1", INJ_SPEC=json.dumps(spec)))
        if r.returncode != 0 or not os.path.exists(f"{tdir}/diffphot.csv"):
            print("fail", mid, r.stderr[-300:], flush=True); continue
        res = pd.read_csv(f"{tdir}/diffphot.csv")
        for im in inj:
            q = res[res.image == im]
            if q.empty:
                continue
            sig = float(q.sig.iloc[0]); fo = go = fc = fp = fp2 = fp4 = np.nan; kept = ""
            st = glob.glob(f"{tdir}/stamps/{mid}_{im}_sig*.fits")
            if st:
                os.makedirs(f"{work}/stamps_kept", exist_ok=True)
                kept = f"{work}/stamps_kept/t{t}_" + os.path.basename(st[0]); shutil.copy(st[0], kept)
                fo, go, fc = flare_offset(st[0]); fp = flare_peak_offset(st[0]); fp2 = flare_peak_offset(st[0], smooth_arcsec=0.1); fp4 = flare_peak_offset(st[0], rmax=0.4)
            rows.append(dict(trial=t, MatchID=mid, image=im, inj_ujy=flux, inj_off_arcsec=ioff, sig=sig,
                             flux_ujy=float(q.flux_ujy.iloc[0]), err_ujy=float(q.err_ujy.iloc[0]),
                             flare_off_arcsec=fo, gal_off_arcsec=go, flare_cen_off_arcsec=fc, flare_peak_off_arcsec=fp, flare_peak2_off_arcsec=fp2, flare_peak_r04_off_arcsec=fp4, stamp=kept))
        shutil.rmtree(tdir, ignore_errors=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"trial {t}: {len(rows)} injected images so far", flush=True)
