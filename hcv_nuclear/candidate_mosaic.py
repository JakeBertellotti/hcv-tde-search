"""
Per-candidate figure: HSC MagAper2 minus its per-filter median vs time (the brightness of the
photocentre), and a time-ordered stitch of every observed HST epoch (public HLA cutouts).
Each tile is 2" across, shown with one fixed asinh stretch per filter (taken from that filter's
median image) so brightness changes between epochs are directly comparable. Lime cross: the
HSC catalogue position (MatchRA/Dec); red dot: that epoch's measured photocentre (SourceRA/Dec).

usage: python candidate_mosaic.py DET.csv CUTOUT_DIR HCV_LC.csv CANDIDATES.csv OUTDIR
"""
import os, sys, warnings
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS
warnings.filterwarnings("ignore")

det_csv, cut_dir, lc_csv, cand_csv, outdir = sys.argv[1:6]
det = pd.read_csv(det_csv)
lc = pd.read_csv(lc_csv, usecols=["MatchID", "ImageName", "MagErr"])
cand = pd.read_csv(cand_csv)
det = det.merge(lc.drop_duplicates(["MatchID", "ImageName"]), on=["MatchID", "ImageName"], how="left")
det["band"] = det["Detector"].str.replace("/", "_") + "_" + det["Filter"]
HALF = 1.0  # arcsec


def tile(path, ra, dec, sra, sdec):
    h = fits.open(path)
    hdu = next(x for x in h if x.data is not None and x.data.ndim == 2)
    w = WCS(hdu.header)
    scale = abs(w.proj_plane_pixel_scales()[0].to_value("deg")) * 3600
    x, y = w.world_to_pixel_values(ra, dec)
    n = int(round(HALF / scale))
    xi, yi = int(round(float(x))), int(round(float(y)))
    big = hdu.data.astype(float)
    big = big - np.nanmedian(big)                      # per-tile sky (the 5" cutout is mostly sky)
    img = big[max(yi - n, 0):yi + n + 1, max(xi - n, 0):xi + n + 1]
    ps = None
    if np.isfinite(sra):
        px, py = w.world_to_pixel_values(sra, sdec)
        ps = (float(px) - (xi - n), float(py) - (yi - n))
    return img, (float(x) - (xi - n), float(y) - (yi - n)), ps, scale


cmap = plt.get_cmap("tab10")
for mid, g in det.groupby("MatchID"):
    c = cand[cand.MatchID == mid]
    grade = "/".join(sorted(set(c.grade)))
    g = g.sort_values("StartMJD").reset_index(drop=True)
    good = g.MagAper2.notna() & (g.MagAper2 < 90) & (g.Det == "Y")
    g["dmag"] = np.where(good, g.MagAper2 - g[good].groupby("band").MagAper2.transform("median").reindex(g.index), np.nan)
    bands = list(dict.fromkeys(g.band))
    col = {b: cmap(i % 10) for i, b in enumerate(bands)}
    tiles = []
    for _, r in g.iterrows():
        p = f"{cut_dir}/{mid}/{r.ImageName}.fits"
        if os.path.exists(p):
            try:
                tiles.append((r, *tile(p, r.MatchRA, r.MatchDec, r.SourceRA if r.Det == "Y" else np.nan, r.SourceDec)))
            except Exception:
                pass
    stretch = {}
    for b in bands:
        st = [t[1] for t in tiles if t[0].band == b and t[1].size > 4]
        if st:
            sh = min(s.shape for s in st)
            med = np.nanmedian([s[:sh[0], :sh[1]] for s in st], axis=0)
            noise = 1.4826 * np.nanmedian(np.abs(st[0] - np.nanmedian(st[0])))
            hi = max(np.nanpercentile(med, 99.5), 5 * noise)
            stretch[b] = (-noise, 1.6 * hi)
    ncol = 12
    nrow = int(np.ceil(len(tiles) / ncol))
    fig = plt.figure(figsize=(ncol * 1.25, 3.9 + nrow * 1.45))
    gs = fig.add_gridspec(1 + nrow, ncol, height_ratios=[3.0] + [1.3] * nrow, hspace=0.6, wspace=0.05)
    ax = fig.add_subplot(gs[0, :])
    for b in bands:
        s = g[(g.band == b) & g.dmag.notna()]
        ax.errorbar(s.StartMJD, s.dmag, yerr=s.MagErr.fillna(0), fmt="o", ms=4, color=col[b], label=b.split("_")[-1], capsize=0)
    for _, e in c.iterrows():
        ax.axvspan(e.t_start - 3, e.t_end + 3, color="gold", alpha=0.35, lw=0)
    ax.axhline(0, color="k", lw=0.6)
    ax.invert_yaxis()
    ax.set_xlabel("MJD", labelpad=1)
    ax.set_ylabel("MagAper2 − median (mag)\n(up = brighter)")
    ax.legend(ncol=min(len(bands), 8), fontsize=7, loc="best")
    z = c.z.iloc[0]
    ax.set_title(f"MatchID {mid}  grade {grade}  {c.TargetName.iloc[0]}  z={z:.2f}" if np.isfinite(z) else
                 f"MatchID {mid}  grade {grade}  {c.TargetName.iloc[0]}", fontsize=10)
    for k, (r, img, (cx, cy), ps, scale) in enumerate(tiles):
        a = fig.add_subplot(gs[1 + k // ncol, k % ncol])
        lo, hi = stretch.get(r.band, np.nanpercentile(img, [1, 99.7]))
        v = np.arcsinh(np.clip((img - lo) / (hi - lo), 0, None) * 10) / np.arcsinh(10)
        a.imshow(v, origin="lower", cmap="gray_r", vmin=0, vmax=1)
        a.plot(cx, cy, "+", color="lime", ms=7, mew=0.8)
        if ps:
            a.plot(*ps, ".", color="red", ms=3)
        inep = any((r.StartMJD >= e.t_start - 3) & (r.StartMJD <= e.t_end + 3) for _, e in c.iterrows())
        for sp in a.spines.values():
            sp.set_color(col[r.band]); sp.set_linewidth(3 if inep else 1.5)
        a.set_xticks([]); a.set_yticks([])
        dm = f"{r.dmag:+.2f}" if np.isfinite(r.dmag) else "n/d"
        a.set_title(f"{r.StartMJD:.0f} {r.Filter}\nΔ{dm}", fontsize=6, pad=2, color="darkorange" if inep else "k")
    fig.text(0.01, 0.005, "Tiles 2\" across, time-ordered; fixed stretch per filter. Lime + = catalogue position, red · = "
             "epoch photocentre. Gold band / thick frame = candidate episode. n/d = not detected by HSC.", fontsize=7)
    fig.savefig(f"{outdir}/{grade}_{mid}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(mid, grade, len(tiles), "tiles")
