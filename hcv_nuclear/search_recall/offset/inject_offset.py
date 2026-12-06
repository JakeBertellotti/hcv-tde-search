"""Offset-test efficiency for TRUE nuclear flares. For each kept source (real HLA cutouts, run_offset.py KEEP_N) and
trial: pick one visit at random, add a point source (Gaussian, FWHM 0.10" ACS/UVIS, 0.16" WFC3/IR; flux flat in log
between 0.02 and 3 uJy) at the galaxy light peak of each image of that visit (peak of the 1-px-smoothed image within
0.5" of the HSC position), rerun diffphot.py with stamps, and measure flare_off exactly as nuclear_check.py does
(centroid of the positive difference residual within 0.3" of the reference-image light peak), and also relative
to the stamp centre (flare_cen_off_arcsec; diffphot re-centres every stamp on the galaxy light peak).
usage: python inject_offset.py KEEP_DIR WORKDIR N_TRIALS OUT.csv"""
import glob, os, re, shutil, subprocess, sys, warnings
import numpy as np, pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter
warnings.filterwarnings("ignore")
keep, work, ntr, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
HERE = os.path.dirname(os.path.abspath(__file__))
DIFF = os.path.join(HERE, "..", "..", "..", "hst_images", "diffphot.py")
C_ANG = 2.99792458e18
WFC3IR_ZP = {"F098M": 25.6674, "F105W": 26.2637, "F110W": 26.8223, "F125W": 26.2303, "F140W": 26.4524, "F160W": 25.9463}
rng = np.random.default_rng(3)


def to_ujy(h, path):
    if "PHOTFLAM" in h:
        return h["PHOTFLAM"] * h["PHOTPLAM"] ** 2 / C_ANG / 1e-29
    f = re.search(r"_(f\d+\w*)\.fits$", path).group(1).upper()
    return 10 ** (-0.4 * (WFC3IR_ZP[f] - 23.9))


from offset_measure import flare_offset, flare_peak_offset  # noqa: E402


ids = sorted(int(os.path.basename(d)) for d in glob.glob(f"{keep}/*") if os.path.isdir(d))
rows = []
for t in range(ntr):
    for mid in ids:
        tdir = f"{work}/t{t}"; src = f"{keep}/{mid}"
        shutil.rmtree(tdir, ignore_errors=True); os.makedirs(f"{tdir}/cut/{mid}")
        det = pd.read_csv(f"{src}/detailed.csv")
        files = sorted(f for f in glob.glob(f"{src}/*.fits"))
        visits = sorted({os.path.basename(f).rsplit("_", 3)[0] for f in files})
        v = visits[rng.integers(len(visits))]
        flux = float(10 ** rng.uniform(np.log10(0.02), np.log10(3.0)))
        # half the trials nuclear, half off-nuclear (0.15-1.0", random PA) to measure how well the offset cut rejects SNe-like flares
        ioff = 0.0 if rng.random() < 0.5 else float(rng.uniform(0.15, 1.0)); pa = float(rng.uniform(0, 2 * np.pi))
        p = det[["MatchRA", "MatchDec"]].iloc[0]
        inj = []
        for f in files:
            dst = f"{tdir}/cut/{mid}/{os.path.basename(f)}"
            if os.path.basename(f).rsplit("_", 3)[0] != v:
                os.symlink(os.path.abspath(f), dst); continue
            hd = fits.open(f); h = hd[0].header; data = hd[0].data.astype(float)
            scale = abs(h.get("CD2_2", np.nan)) * 3600
            x0, y0 = WCS(h).all_world2pix(p.MatchRA, p.MatchDec, 0)
            yy, xx = np.indices(data.shape)
            sm = gaussian_filter(np.nan_to_num(data), 1.0)
            near = np.hypot(xx - x0, yy - y0) * scale <= 0.5
            y, x = np.unravel_index(np.where(near, sm, -np.inf).argmax(), sm.shape)
            x, y = x + ioff / scale * np.cos(pa), y + ioff / scale * np.sin(pa)
            s = (0.16 if "wfc3_ir" in f else 0.10) / scale / 2.355
            g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s)); g /= g.sum()
            hd[0].data = (data + g * flux / to_ujy(h, f)).astype(np.float32)
            hd.writeto(dst, overwrite=True)
            inj.append(os.path.basename(f)[:-5])
        r = subprocess.run([sys.executable, DIFF, f"{src}/detailed.csv", f"{tdir}/cut", f"{tdir}/out", str(mid)],
                           capture_output=True, text=True, env=dict(os.environ, DIFFPHOT_NO_PNG="1", DIFFPHOT_SAVE_FITS="1"))
        if r.returncode != 0 or not os.path.exists(f"{tdir}/out/diffphot.csv"):
            continue
        res = pd.read_csv(f"{tdir}/out/diffphot.csv")
        for im in inj:
            q = res[res.image == im]
            if q.empty:
                continue
            sig = float(q.sig.iloc[0]); fo = go = fc = fp = np.nan
            st = glob.glob(f"{tdir}/out/stamps/{mid}_{im}_sig*.fits")
            if st:
                fo, go, fc = flare_offset(st[0]); fp = flare_peak_offset(st[0])
            rows.append(dict(trial=t, MatchID=mid, image=im, inj_ujy=flux, sig=sig, flare_off_arcsec=fo, gal_off_arcsec=go, flare_cen_off_arcsec=fc, inj_off_arcsec=ioff, flare_peak_off_arcsec=fp))
        shutil.rmtree(tdir, ignore_errors=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"trial {t}: {len(rows)} injected images so far", flush=True)
