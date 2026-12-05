"""
Is the flare at the galaxy centre?  For each object and each positive >= 3 sigma image:
  gal_off   : offset (arcsec) of the galaxy light peak in the aligned REFERENCE from the
              aperture position (the HSC position the photometry is measured at)
  flare_off : offset of the light-weighted centroid of the positive DIFFERENCE residual from
              the galaxy light peak
Light peaks are found after Gaussian smoothing (sigma 1 px) within 0.5" of the stamp centre;
the residual centroid uses pixels within 0.3" of the galaxy peak.
usage: python nuclear_check.py STAMPS_ROOT IDS... > table
"""
import glob, sys
import numpy as np, pandas as pd
from astropy.io import fits
from scipy.ndimage import gaussian_filter

root, ids = sys.argv[1], sys.argv[2:]
rows = []
for mid in ids:
    for f in sorted(glob.glob(f"{root}/{mid}/stamps/*.fits")):
        h = fits.open(f)
        hd = h[0].header
        if hd["SIG"] < 3:
            continue
        sc = hd["PIXSCALE"]
        ref, diff = h["REFERENCE"].data.astype(float), h["DIFFERENCE"].data.astype(float)
        n = ref.shape[0]; c = (n - 1) / 2
        yy, xx = np.indices(ref.shape)
        rr = np.hypot(yy - c, xx - c) * sc
        sm = gaussian_filter(ref, 1.0)
        gy, gx = np.unravel_index(np.where(rr <= 0.5, sm, -np.inf).argmax(), sm.shape)
        # sub-pixel peak: centroid of the 3x3 around the max
        sub = np.clip(sm[gy - 1:gy + 2, gx - 1:gx + 2] - sm[gy - 1:gy + 2, gx - 1:gx + 2].min(), 0, None)
        oy, ox = np.indices(sub.shape)
        gy, gx = gy - 1 + (sub * oy).sum() / sub.sum(), gx - 1 + (sub * ox).sum() / sub.sum()
        m = np.hypot(yy - gy, xx - gx) * sc <= 0.3
        pos = np.where(m, np.clip(gaussian_filter(diff, 1.0), 0, None), 0)
        fy, fx = (pos * yy).sum() / pos.sum(), (pos * xx).sum() / pos.sum()
        # contrast of the galaxy peak (is there a well-defined centre?)
        contrast = sm[int(round(gy)), int(round(gx))] / max(np.median(sm[(rr > 0.5) & (rr < 1.0)]), 1e-12)
        rows.append(dict(MatchID=int(mid), band=hd["BAND"], mjd=round(hd["MJD"], 1), sig=round(hd["SIG"], 1),
                         gal_off_arcsec=round(np.hypot(gy - c, gx - c) * sc, 3),
                         flare_off_arcsec=round(np.hypot(fy - gy, fx - gx) * sc, 3),
                         peak_contrast=round(contrast, 1), pixscale=sc))
d = pd.DataFrame(rows)
d.to_csv(f"{root}/nuclear_check_per_image.csv", index=False)
s = d.groupby("MatchID").agg(n_img=("sig", "size"), max_sig=("sig", "max"), gal_off_med=("gal_off_arcsec", "median"),
                             flare_off_med=("flare_off_arcsec", "median"), flare_off_min=("flare_off_arcsec", "min"),
                             contrast=("peak_contrast", "median")).reset_index()
s.to_csv(f"{root}/nuclear_check_summary.csv", index=False)
print(s.to_string(index=False))
