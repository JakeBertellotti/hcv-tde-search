"""
Difference-image forced photometry at the nucleus from per-visit HLA cutouts.

Per camera+filter band:
  * every cutout is shifted (sub-pixel) so the target sits at the same pixel
  * reference = median of the OTHER visits in that band (leave-one-out)
  * difference = visit - reference; aperture flux at the target
  * noise = robust scatter of the same aperture placed on a ring 0.3-1.0" from the target
    in the same difference image (includes host-subtraction residuals)
  * for the most significant visit: centroid offset of the residual, the
    fraction of flux in its brightest pixel (cosmic ray-like if high), and the
    most negative value near the target (misalignment dipole if strongly negative)
Fluxes in microJansky (AB) from PHOTFLAM / PHOTPLAM.

usage: INJ_SPEC=JSON python diffphot_inj.py HSC_DETAILED.csv CUTOUT_DIR OUTDIR MATCHID [MATCHID ...]
"""
import glob
import os
import re
import sys
import warnings

import matplotlib
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import shift as nd_shift

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
C_ANG = 2.99792458e18
# WFC3/IR AB zeropoints (e-/s), STScI; the HLA IR cutouts carry no PHOTFLAM
WFC3IR_ZP = {"F098M": 25.6674, "F105W": 26.2637, "F110W": 26.8223, "F125W": 26.2303,
             "F140W": 26.4524, "F160W": 25.9463, "F127M": 24.6412, "F139M": 24.4793, "F153M": 24.4630}
det_csv, cut_dir, outdir = sys.argv[1:4]
ids = [int(x) for x in sys.argv[4:]]
os.makedirs(outdir, exist_ok=True)
det = pd.read_csv(det_csv)
mjd_of = det.groupby("ImageName")["StartMJD"].min()


def band_of(name):
    m = re.search(r"_(acs_wfc|acs_hrc|wfc3_uvis|wfc3_ir|wfpc2(?:_pc|_wf)?)_(f\d+\w*)$", name)
    return f"{m.group(1)}_{m.group(2)}".upper() if m else None


def load(path, ra, dec):
    h = fits.open(path)[0]
    data = h.data.astype(float)
    if data is None or data.ndim != 2 or not np.isfinite(data).any() or np.nanmax(np.abs(data)) == 0:
        return None
    w = WCS(h.header)
    x, y = w.all_world2pix(ra, dec, 0)
    scale = abs(h.header.get("CD2_2", np.nan)) * 3600
    ny, nx = data.shape
    cx, cy = (nx - 1) / 2, (ny - 1) / 2
    data = np.nan_to_num(data)
    shifted = nd_shift(data, (cy - y, cx - x), order=3, mode="constant", cval=0.0)
    if "PHOTFLAM" in h.header:
        to_ujy = h.header["PHOTFLAM"] * h.header["PHOTPLAM"] ** 2 / C_ANG / 1e-29
    else:
        filt = re.search(r"_(f\d+\w*)\.fits$", path).group(1).upper()
        if filt not in WFC3IR_ZP:
            return None                     # no calibration available: skip this image
        to_ujy = 10 ** (-0.4 * (WFC3IR_ZP[filt] - 23.9))
    return shifted, scale, to_ujy


def sky_level(img, scale, r_in=1.5, r_out=None):
    """Median in an annulus (default: everything beyond r_in arcsec)."""
    ny, nx = img.shape
    yy, xx = np.indices(img.shape)
    rr = np.hypot(xx - (nx - 1) / 2, yy - (ny - 1) / 2) * scale
    m = (rr >= r_in) & ((rr <= r_out) if r_out else True) & (img != 0)
    return np.median(img[m]) if m.sum() > 10 else 0.0


MASK_R = 1.5     # arcsec: the target region is excluded from the registration
STAMP = 80       # pixels kept for the photometry after registration


def _centroid(img, y, x, h=4):
    from scipy.ndimage import center_of_mass
    y, x = int(round(y)), int(round(x))
    if y - h < 0 or x - h < 0 or y + h + 1 > img.shape[0] or x + h + 1 > img.shape[1]:
        return np.nan, np.nan
    sub = img[y - h:y + h + 1, x - h:x + h + 1]
    sub = np.clip(sub - np.median(sub), 0, None)
    if sub.sum() <= 0:
        return np.nan, np.nan
    cy, cx = center_of_mass(sub)
    return y - h + cy, x - h + cx


def field_shift(img, ref, scale, search=1.0):
    """Offset (pixels, to apply to img) from compact field sources outside MASK_R of the target:
    sources found in ref, re-found in img within `search` arcsec, median of the centroid offsets.
    Returns (shift, n_sources_agreeing)."""
    from scipy.ndimage import gaussian_filter, maximum_filter
    n = img.shape[0]
    c = (n - 1) / 2
    yy, xx = np.indices(img.shape)
    rr = np.hypot(yy - c, xx - c) * scale
    sr, si = gaussian_filter(ref, 1.5), gaussian_filter(img, 1.5)
    good = ref != 0
    bg = np.median(sr[good]) if good.any() else 0
    noise = 1.4826 * np.median(np.abs(sr[good] - bg)) if good.any() else 1
    R = int(np.ceil(search / scale))
    edge = R + 6
    pk = (sr == maximum_filter(sr, 11)) & (sr > bg + 10 * noise) & (rr > MASK_R)
    pk &= (yy > edge) & (yy < n - edge) & (xx > edge) & (xx < n - edge)
    pts = np.argwhere(pk)
    pts = pts[np.argsort(-sr[pk])][:15]
    offs = []
    for y, x in pts:
        win = si[y - R:y + R + 1, x - R:x + R + 1]
        if win.size == 0 or not np.isfinite(win).all() or (img[y - R:y + R + 1, x - R:x + R + 1] == 0).mean() > 0.2:
            continue
        ky, kx = np.unravel_index(win.argmax(), win.shape)
        y1, x1 = _centroid(img, y - R + ky, x - R + kx)
        y0, x0 = _centroid(ref, y, x)
        if np.isfinite([y0, x0, y1, x1]).all():
            offs.append((y0 - y1, x0 - x1))
    if not offs:
        return np.zeros(2), 0, np.zeros((0, 2))
    offs = np.array(offs)
    med = np.median(offs, axis=0)
    agree = int((np.hypot(*(offs - med).T) < 1.0).sum())
    return med, agree, offs


def norm(im):
    g = im[im != 0]
    if g.size < 100:
        return im * 0
    m = np.median(g)
    return np.where(im != 0, (im - m) / (1.4826 * np.median(np.abs(g - m)) + 1e-30), 0)


def programme_shifts(entries):
    """One shift per (programme, pixel scale): all filters and visits of a programme share its WCS
    solution, so field-source offsets are pooled over all its images, measured against the median
    (noise-normalised) image of the programme with the most images at that pixel scale."""
    out, info = {}, {}
    for sc in {round(e[4], 3) for e in entries}:
        grp = [e for e in entries if round(e[4], 3) == sc]
        progs = pd.Series([e[0] for e in grp])
        anchor = progs.value_counts().idxmax()
        shp = pd.Series([e[3].shape for e in grp]).mode()[0]
        ref = np.median([norm(e[3]) for e in grp if e[0] == anchor and e[3].shape == shp], axis=0)
        for prog in progs.unique():
            if prog == anchor:
                out[(prog, sc)] = np.zeros(2)
                info[(prog, sc)] = "anchor"
                continue
            allo = [field_shift(norm(e[3]), ref, sc)[2] for e in grp if e[0] == prog and e[3].shape == shp]
            allo = np.vstack([o for o in allo if len(o)]) if any(len(o) for o in allo) else np.zeros((0, 2))
            if len(allo) < 3:
                out[(prog, sc)] = np.zeros(2)
                info[(prog, sc)] = f"no field match ({len(allo)})"
                continue
            med = np.median(allo, axis=0)
            close = allo[np.hypot(*(allo - med).T) < 1.0]
            if not (len(close) >= 8 or (len(close) >= 3 and len(close) >= 0.3 * len(allo))):   # offsets disagree: no trustworthy shift
                out[(prog, sc)] = np.zeros(2)
                info[(prog, sc)] = f"inconsistent field match ({len(close)}/{len(allo)}): WCS kept"
                continue
            med = np.median(close, axis=0)
            out[(prog, sc)] = med
            info[(prog, sc)] = f"{len(close)}/{len(allo)} source offsets agree"
    return out, info


def aperture_mask(shape, cx, cy, r):
    yy, xx = np.indices(shape)
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2


def galaxy_peak(med, scale, rmax=0.8):
    """Offset (pixels dy, dx) of the galaxy light peak from the stamp centre, and its S/N.
    Smoothed (sigma 1 px) median image; maximum within rmax arcsec; sub-pixel by a 3x3 centroid."""
    from scipy.ndimage import gaussian_filter
    n = med.shape[0]
    c = (n - 1) / 2
    sm = gaussian_filter(med, 1.0)
    yy, xx = np.indices(med.shape)
    rr = np.hypot(yy - c, xx - c) * scale
    bgm = (rr > 1.5) & (med != 0)
    if bgm.sum() < 50:
        return np.zeros(2), 0.0
    bg = np.median(sm[bgm])
    noise = 1.4826 * np.median(np.abs(sm[bgm] - bg)) + 1e-30
    gy, gx = np.unravel_index(np.where(rr <= rmax, sm, -np.inf).argmax(), sm.shape)
    snr = (sm[gy, gx] - bg) / noise
    if not (1 <= gy < n - 1 and 1 <= gx < n - 1):
        return np.zeros(2), 0.0
    sub = sm[gy - 1:gy + 2, gx - 1:gx + 2]
    sub = np.clip(sub - sub.min(), 0, None)
    if sub.sum() <= 0:
        return np.zeros(2), 0.0
    oy, ox = np.indices(sub.shape)
    py, px = gy - 1 + (sub * oy).sum() / sub.sum(), gx - 1 + (sub * ox).sum() / sub.sum()
    # a peak on the search boundary is a neighbour's flank, not this galaxy's centre
    if np.hypot(py - c, px - c) * scale > rmax - 0.05:
        return np.zeros(2), 0.0
    return np.array([py - c, px - c]), float(snr)


def dipole_ratio(diff, scale, r_arc=0.5):
    """-(negative)/(positive) smoothed residual within r_arc of the centre: ~0 for a point source,
    ~1 for a misalignment dipole."""
    from scipy.ndimage import gaussian_filter
    n = diff.shape[0]
    c = (n - 1) / 2
    yy, xx = np.indices(diff.shape)
    m = np.hypot(yy - c, xx - c) * scale <= r_arc
    sm = gaussian_filter(diff, 1.0)[m]
    pos, neg = sm[sm > 0].sum(), sm[sm < 0].sum()
    return float(-neg / pos) if pos > 0 else np.nan


def measure(diff, scale, to_ujy):
    ny, nx = diff.shape
    cx, cy = (nx - 1) / 2, (ny - 1) / 2
    r = max(0.15 / scale, 1.6)           # ~0.15" radius, at least 1.6 px
    flux = diff[aperture_mask(diff.shape, cx, cy, r)].sum()
    sums = []
    for rad in np.arange(0.3, 1.01, 0.1) / scale:
        for ang in np.linspace(0, 2 * np.pi, max(6, int(2 * np.pi * rad / (2 * r))), endpoint=False):
            px, py = cx + rad * np.cos(ang), cy + rad * np.sin(ang)
            if r < px < nx - r and r < py < ny - r:
                sums.append(diff[aperture_mask(diff.shape, px, py, r)].sum())
    sums = np.array(sums)
    noise = 1.4826 * np.median(np.abs(sums - np.median(sums))) if len(sums) > 5 else np.nan
    # residual shape diagnostics within 0.4"
    m = aperture_mask(diff.shape, cx, cy, 0.4 / scale)
    sub = np.where(m, diff, 0)
    pos = np.clip(sub, 0, None)
    if pos.sum() > 0:
        yy, xx = np.indices(diff.shape)
        off = np.hypot((pos * xx).sum() / pos.sum() - cx, (pos * yy).sum() / pos.sum() - cy) * scale
        peak_frac = pos.max() / pos[aperture_mask(diff.shape, cx, cy, r)].sum() if flux > 0 else np.nan
    else:
        off, peak_frac = np.nan, np.nan
    neg = sub.min() / max(sub.max(), 1e-12)
    return flux * to_ujy, noise * to_ujy, off, peak_frac, neg


rows, stamps = [], {}
for mid in ids:
    files = glob.glob(f"{cut_dir}/{mid}/*.fits")
    pos = det[det["MatchID"] == mid][["MatchRA", "MatchDec"]].iloc[0]
    imgs = {}
    for f in files:
        name = os.path.basename(f)[:-5]
        b = band_of(name)
        r = load(f, pos.MatchRA, pos.MatchDec)
        if b is None or r is None or name not in mjd_of:
            continue
        imgs.setdefault(b, []).append((mjd_of[name], name, *r))
    entries = [(n.split("_")[1], b, n, im, sc) for b, l in imgs.items() for (m, n, im, sc, tu) in l]
    pshift, pinfo = programme_shifts(entries)
    for (prog, sc), q in pshift.items():
        print(f"  {mid} programme {prog} scale {sc}: shift {np.hypot(*q) * sc:.2f} arcsec ({pinfo[(prog, sc)]})")
    for b, l in imgs.items():
        imgs[b] = [(m, n, nd_shift(im, pshift[(n.split("_")[1], round(sc, 3))], order=3, mode="constant", cval=0.0),
                    sc, tu) for (m, n, im, sc, tu) in l]
    # re-centre on the galaxy light peak (per band; bands where the galaxy is faint borrow the median offset)
    goff = {}
    for b, l in imgs.items():
        if len(l) >= 3:
            sc = l[0][3]
            shp = pd.Series([x[2].shape for x in l]).mode()[0]
            med = np.median([x[2] - sky_level(x[2], sc) for x in l if x[2].shape == shp], axis=0)
            q, snr = galaxy_peak(med, sc)
            goff[b] = (q * sc, snr)                   # arcsec
    good = [v[0] for v in goff.values() if v[1] >= 5]
    fallback = np.median(good, axis=0) if good else np.zeros(2)
    gal_off = {}
    for b, l in imgs.items():
        if not l:
            continue
        sc = l[0][3]
        off_as = goff[b][0] if b in goff and goff[b][1] >= 5 else fallback
        gal_off[b] = float(np.hypot(*off_as))
        imgs[b] = [(m, n, nd_shift(im, -off_as / sc, order=3, mode="constant", cval=0.0), s2, tu)
                   for (m, n, im, s2, tu) in l]
    for b, lst in imgs.items():
        lst.sort()
        if len(lst) < 3:
            continue
        scale = lst[0][3]
        shp = pd.Series([x[2].shape for x in lst]).mode()[0]
        lst = [x for x in lst if x[2].shape == shp]
        if len(lst) < 3:
            continue
        cube = np.array([x[2] for x in lst])
        cube = np.array([im - sky_level(im, scale) for im in cube])
        shifts = [pshift[(x[1].split("_")[1], round(x[3], 3))] for x in lst]
        n0 = cube.shape[1]
        k0 = (n0 - STAMP) // 2
        cube = cube[:, k0:k0 + STAMP, k0:k0 + STAMP]
        # --- injection (search_recall/offset copy only): add a Gaussian point source in the FINAL aligned,
        # galaxy-re-centred frame, so a nuclear fake lands exactly where the photometry is measured.
        # INJ_SPEC = JSON {image_name: [flux_uJy, dx_arcsec, dy_arcsec]}
        if os.environ.get("INJ_SPEC"):
            import json as _json
            spec = _json.loads(os.environ["INJ_SPEC"])
            yy_, xx_ = np.indices(cube.shape[1:]); c_ = (cube.shape[1] - 1) / 2
            for i, x in enumerate(lst):
                if x[1] in spec:
                    fl, dx, dy = spec[x[1]]
                    s_ = (0.16 if "wfc3_ir" in x[1] else 0.10) / scale / 2.355
                    g_ = np.exp(-((xx_ - c_ - dx / scale) ** 2 + (yy_ - c_ - dy / scale) ** 2) / (2 * s_ * s_))
                    cube[i] = cube[i] + g_ / g_.sum() * fl / x[4]
        lst = [(m, n, cube[i], sc, tu) for i, (m, n, _, sc, tu) in enumerate(lst)]
        band_rows = []
        for i, (mjd, name, img, scale, to_ujy) in enumerate(lst):
            ref = np.median(np.delete(cube, i, axis=0), axis=0)
            diff = img - ref
            diff = diff - sky_level(diff, scale, r_in=0.6, r_out=1.5)
            flux, noise, off, pkf, neg = measure(diff, scale, to_ujy)
            dip = dipole_ratio(diff, scale)
            n0 = ref.shape[0]
            ref_ap = ref[aperture_mask(ref.shape, (n0 - 1) / 2, (n0 - 1) / 2, max(0.15 / scale, 1.6))].sum() * to_ujy
            band_rows.append(dict(match_id=mid, band=b, mjd=mjd, image=name, flux_ujy=flux, err_ring_ujy=noise,
                                  ref_ap_ujy=ref_ap, prog=name.split("_")[1],
                                  shift_arcsec=float(np.hypot(*shifts[i]) * scale),
                                  centroid_off_arcsec=off, brightest_pixel_frac=pkf, neg_to_pos=neg, scale=scale,
                                  dipole=dip, gal_recentre_arcsec=gal_off.get(b, 0.0)))
            stamps[(mid, name)] = (img, ref, diff, scale)
        br = pd.DataFrame(band_rows)
        # visit-to-visit scatter at the nucleus captures registration/PSF residuals the ring misses
        f = br["flux_ujy"].to_numpy()
        temporal = 1.4826 * np.median(np.abs(f - np.median(f)))
        br["err_temporal_ujy"] = temporal
        br["err_ujy"] = np.maximum(br["err_ring_ujy"], temporal)
        br["flux_ujy"] = br["flux_ujy"] - np.median(f)     # relative to the typical (quiescent) level
        br["sig"] = br["flux_ujy"] / br["err_ujy"]
        br["frac_change"] = br["flux_ujy"] / br["ref_ap_ujy"]
        rows += br.to_dict("records")

df = pd.DataFrame(rows)
df.to_csv(f"{outdir}/diffphot.csv", index=False)

if os.environ.get("DIFFPHOT_SAVE_FITS") == "1":
    # visit / reference / difference stamps (aligned, target at the centre pixel) for every image
    # at |sig| >= 3, as a 3-extension FITS file per image; units uJy per pixel
    for r in df[np.abs(df["sig"]) >= 3].itertuples():
        img, ref, diff, scale = stamps[(r.match_id, r.image)]
        conv = r.flux_ujy / max(diff[aperture_mask(diff.shape, (diff.shape[1] - 1) / 2, (diff.shape[0] - 1) / 2,
                                                   max(0.15 / scale, 1.6))].sum(), 1e-30) if False else None
        hdr = fits.Header()
        hdr["MATCHID"] = int(r.match_id); hdr["BAND"] = r.band; hdr["MJD"] = float(r.mjd)
        hdr["IMAGE"] = r.image; hdr["SIG"] = float(r.sig); hdr["FLUXUJY"] = float(r.flux_ujy)
        hdr["PIXSCALE"] = (float(scale), "arcsec/pixel"); hdr["BUNIT"] = "native (e-/s or counts/s) after sky subtraction"
        hdr["COMMENT"] = "Target at centre pixel; north up (HLA cutout orientation); ext1 visit, ext2 reference, ext3 difference"
        hl = fits.HDUList([fits.PrimaryHDU(header=hdr),
                           fits.ImageHDU(img.astype(np.float32), name="VISIT"),
                           fits.ImageHDU(ref.astype(np.float32), name="REFERENCE"),
                           fits.ImageHDU(diff.astype(np.float32), name="DIFFERENCE")])
        os.makedirs(f"{outdir}/stamps", exist_ok=True)
        hl.writeto(f"{outdir}/stamps/{r.match_id}_{r.image}_sig{r.sig:+.1f}.fits", overwrite=True)

# summary + figure per object
summ = []
for mid, g in df.groupby("match_id"):
    g = g.sort_values("mjd")
    pk = g.loc[g["sig"].idxmax()]
    others = g[(g["band"] != pk["band"]) & (np.abs(g["mjd"] - pk["mjd"]) <= 15)]
    same = g[(g["band"] == pk["band"]) & (np.abs(g["mjd"] - pk["mjd"]) <= 100) & (g["image"] != pk["image"])]
    summ.append(dict(match_id=mid, peak_band=pk["band"], peak_mjd=round(pk["mjd"], 1), peak_sig=round(pk["sig"], 1),
                     peak_flux_ujy=round(pk["flux_ujy"], 3), centroid_off_arcsec=round(pk["centroid_off_arcsec"], 3),
                     brightest_pixel_frac=round(pk["brightest_pixel_frac"], 2), neg_to_pos=round(pk["neg_to_pos"], 2),
                     n_visits_ge3sig=int((g["sig"] >= 3).sum()), n_visits=len(g),
                     other_bands_15d=", ".join(f"{r.band}:{r.sig:+.1f}" for r in others.itertuples()) or "none observed",
                     same_band_100d=", ".join(f"{r.mjd - pk['mjd']:+.0f}d:{r.sig:+.1f}" for r in same.itertuples()) or "none"))

    if os.environ.get("DIFFPHOT_NO_PNG") == "1":
        continue
    fig = plt.figure(figsize=(13, 6.5))
    ax = fig.add_axes([0.06, 0.45, 0.9, 0.5])
    for b, h in g.groupby("band"):
        ax.errorbar(h["mjd"], h["sig"], fmt="o-", ms=4, lw=0.6, label=b)
    ax.axhline(3, ls="--", c="grey", lw=0.8)
    ax.axhline(0, c="k", lw=0.5)
    ax.set_ylabel("difference flux / noise")
    ax.set_title(f"HSC {mid}: difference-image photometry at the nucleus")
    ax.legend(fontsize=7, ncol=4)
    others_imgs = [pk["image"]] + list(others.sort_values("sig", ascending=False)["image"][:1])
    k = 0
    for name in others_imgs:
        img, ref, diff, scale = stamps[(mid, name)]
        lab = df[(df["match_id"] == mid) & (df["image"] == name)].iloc[0]
        lim = np.nanpercentile(np.abs(diff), 99.5) or 1
        for j, (arr, t) in enumerate([(img, "visit"), (ref, "reference"), (diff, "difference")]):
            a = fig.add_axes([0.06 + (k * 3 + j) * 0.15, 0.04, 0.14, 0.33])
            if t == "difference":
                a.imshow(arr, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
            else:
                lo, hi = np.nanpercentile(img, [1, 99.7])
                a.imshow(arr, origin="lower", cmap="gray", vmin=lo, vmax=hi)
            n = arr.shape[0]
            a.add_patch(plt.Circle(((n - 1) / 2, (n - 1) / 2), max(0.15 / scale, 1.6), fill=False, ec="lime", lw=0.8))
            a.set_xticks([]); a.set_yticks([])
            a.set_title(f"{lab['band']} {t}\nMJD {lab['mjd']:.0f}  {lab['sig']:+.1f}σ" if j == 0 else t, fontsize=7)
        k += 1
    fig.savefig(f"{outdir}/{mid}.png", dpi=110)
    plt.close(fig)

s = pd.DataFrame(summ)
s.to_csv(f"{outdir}/summary.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 80)
print(s.to_string(index=False))
