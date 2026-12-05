"""Quick-look panel per candidate: reference (log stretch) and difference at the most significant image,
with the aperture position (green circle, r=0.15"), the galaxy light peak (cyan +) and the flare
residual centroid (red x). usage: python quicklook.py ROOT OUT.png IDS..."""
import glob, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.io import fits
root, out, ids = sys.argv[1], sys.argv[2], sys.argv[3:]
pi = pd.read_csv(f"{root}/nuclear_check_per_image.csv")
fig, axs = plt.subplots(len(ids), 2, figsize=(6, 3 * len(ids)))
for k, mid in enumerate(ids):
    fs = sorted(glob.glob(f"{root}/{mid}/stamps/*.fits"), key=lambda f: -fits.getheader(f)["SIG"])
    h = fits.open(fs[0]); hd = h[0].header; sc = hd["PIXSCALE"]
    ref, diff = h["REFERENCE"].data, h["DIFFERENCE"].data
    n = ref.shape[0]; c = (n - 1) / 2; w = int(round(1.5 / sc))
    sl = slice(int(c) - w, int(c) + w + 1)
    r = ref[sl, sl]; dd = diff[sl, sl]
    lo, hi = np.nanpercentile(r, [5, 99.8])
    axs[k, 0].imshow(np.arcsinh((r - lo) / max(hi - lo, 1e-12) * 10), origin="lower", cmap="gray")
    lim = np.nanpercentile(np.abs(dd), 99.5) or 1
    axs[k, 1].imshow(dd, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
    for a in axs[k]:
        a.add_patch(plt.Circle((w, w), 0.15 / sc, fill=False, ec="lime", lw=1))
        a.set_xticks([]); a.set_yticks([])
    axs[k, 0].set_title(f"{mid} reference {hd['BAND']}", fontsize=8)
    axs[k, 1].set_title(f"difference MJD {hd['MJD']:.0f} {hd['SIG']:+.1f}σ  (3\"x3\")", fontsize=8)
fig.tight_layout(); fig.savefig(out, dpi=90)
