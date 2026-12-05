"""
Injection-recovery test of diffphot.py: add a point source (Gaussian, FWHM 0.10" ACS/UVIS,
0.16" WFC3/IR) at the target position to every filter of ONE randomly chosen HST visit,
with a random flux, then rerun diffphot and compare the measured difference flux in that
visit with the injected aperture flux. Other files are symlinked unchanged.

usage: python inject_test.py HSC_DETAILED.csv CUTOUT_DIR WORKDIR N_TRIALS MATCHID [MATCHID ...]
"""
import glob, os, re, shutil, subprocess, sys, warnings
import numpy as np, pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
warnings.filterwarnings("ignore")
det_csv, cut_dir, work, ntr = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
ids = [int(x) for x in sys.argv[5:]]
det = pd.read_csv(det_csv)
HERE = os.path.dirname(os.path.abspath(__file__))
C_ANG = 2.99792458e18
WFC3IR_ZP = {"F098M": 25.6674, "F105W": 26.2637, "F110W": 26.8223, "F125W": 26.2303, "F140W": 26.4524, "F160W": 25.9463}
rng = np.random.default_rng(1)

def to_ujy(h, path):
    if "PHOTFLAM" in h:
        return h["PHOTFLAM"] * h["PHOTPLAM"] ** 2 / C_ANG / 1e-29
    f = re.search(r"_(f\d+\w*)\.fits$", path).group(1).upper()
    return 10 ** (-0.4 * (WFC3IR_ZP[f] - 23.9))

rows = []
for t in range(ntr):
    tdir = f"{work}/trial{t}"
    shutil.rmtree(tdir, ignore_errors=True)
    truth = []
    for mid in ids:
        files = sorted(glob.glob(f"{cut_dir}/{mid}/*.fits"))
        visits = sorted({os.path.basename(f).rsplit("_", 3)[0] for f in files})   # hst_PROG_VV
        v = visits[rng.integers(len(visits))]
        flux = float(10 ** rng.uniform(np.log10(0.02), np.log10(3.0)))        # uJy, flat in f_nu
        pos = det[det["MatchID"] == mid][["MatchRA", "MatchDec"]].iloc[0]
        os.makedirs(f"{tdir}/{mid}", exist_ok=True)
        for f in files:
            dst = f"{tdir}/{mid}/{os.path.basename(f)}"
            if os.path.basename(f).rsplit("_", 3)[0] != v:
                os.symlink(f, dst); continue
            hd = fits.open(f); h = hd[0].header; data = hd[0].data.astype(float)
            scale = abs(h.get("CD2_2", np.nan)) * 3600
            x, y = WCS(h).all_world2pix(pos.MatchRA, pos.MatchDec, 0)
            fwhm = (0.16 if "wfc3_ir" in f else 0.10) / scale
            s = fwhm / 2.355
            yy, xx = np.indices(data.shape)
            g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s)); g /= g.sum()
            # Poisson noise of the added source is neglected (sky/host noise dominates at these levels)
            hd[0].data = (data + g * flux / to_ujy(h, f)).astype(np.float32)
            r_ap = max(0.15 / scale, 1.6)
            ap = g[(xx - x) ** 2 + (yy - y) ** 2 <= r_ap ** 2].sum()
            hd.writeto(dst, overwrite=True)
            truth.append(dict(trial=t, match_id=mid, image=os.path.basename(f)[:-5], inj_total_ujy=flux,
                              inj_ap_ujy=flux * ap))
    subprocess.run([sys.executable, f"{HERE}/diffphot.py", det_csv, tdir, f"{tdir}/out", *map(str, ids)],
                   check=True, stdout=subprocess.DEVNULL)
    res = pd.read_csv(f"{tdir}/out/diffphot.csv")
    tr = pd.DataFrame(truth).merge(res, on=["match_id", "image"], how="left")
    rows.append(tr)
    print(f"trial {t}: {len(tr)} injected images", flush=True)
    for m in ids:                                   # keep disk small
        shutil.rmtree(f"{tdir}/{m}", ignore_errors=True)
out = pd.concat(rows, ignore_index=True)
out.to_csv(f"{work}/injection_recovery.csv", index=False)
