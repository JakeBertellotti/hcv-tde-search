"""Combine 3D-HST v4.1.5 (five CANDELS fields): RA, Dec, z_best (+type), log M*, log sSFR,
rest-frame U-V and V-J, rest-frame SDSS u-r, use_phot flag (Skelton+2014), half-light radius.
Classes:
  uvj      : quiescent / starforming, Williams+2009 eq. 4 (z-dependent intercept 0.69/0.59/0.49 for
             z<0.5 / 0.5-1 / >1; the 1<z<2 value is also used above z=2), plus U-V>1.3 and V-J<1.6
  yao_class: red / green / blue from Yao+2023 eqs. 22-23, C = (u-r) - 0.5 - 0.15 log M (|C|<=0.1 green)
Rest-frame filters from the catalogue .rf header: 153 Johnson U, 155 Johnson V, 161 2MASS J,
156 SDSS u, 158 SDSS r.
usage: python build_3dhst_hosts.py 3DHST_DIR OUT.csv"""
import glob, sys
import numpy as np, pandas as pd
d, out = sys.argv[1:3]
frames = []
for fld in ["aegis", "cosmos", "goodsn", "goodss", "uds"]:
    base = f"{d}/{fld}_3dhst_v4.1.5_catalogs/{fld}_3dhst.v4.1.5"
    # SExtractor catalogue; vector columns (FLUX_APER etc.) span 7 columns, so read by position
    pos = {l.split()[2]: int(l.split()[1]) - 1 for l in open(base + ".IR.cat")
           if l.startswith("#") and len(l.split()) > 2 and l.split()[1].isdigit()}
    want = {"NUMBER": "id", "X_WORLD": "ra", "Y_WORLD": "dec", "MAG_AUTO": "MAG_AUTO", "FLUX_RADIUS": "FLUX_RADIUS"}
    cols = sorted((pos[k], v) for k, v in want.items())
    ir = pd.read_csv(base + ".IR.cat", comment="#", sep=r"\s+", header=None, usecols=[c for c, _ in cols],
                     names=None)
    ir.columns = [v for _, v in cols]
    zb = pd.read_csv(base + ".zbest.dat", comment="#", sep=r"\s+", header=None,
                     names=["field", "id", "z_best_s", "use_phot", "use_zgrism", "z_best", "l95", "l68", "u68", "u95"])
    fo = pd.read_csv(base + ".zbest.fout", sep=r"\s+", comment="#", header=None,
                     names=["id", "z", "ltau", "metal", "lage", "Av", "lmass", "lsfr", "lssfr", "la2t", "chi2"])
    fo = fo[pd.to_numeric(fo["id"], errors="coerce").notna()].apply(pd.to_numeric, errors="coerce")
    rfh = open(base + ".zbest.rf").readline().lstrip("#").split()
    rf = pd.read_csv(base + ".zbest.rf", comment="#", sep=r"\s+", header=None, names=rfh)
    rf["UV"] = -2.5 * np.log10(rf["L153"] / rf["L155"])
    rf["VJ"] = -2.5 * np.log10(rf["L155"] / rf["L161"])
    rf["ur"] = -2.5 * np.log10(rf["L156"] / rf["L158"])
    for x in (ir, zb, rf):
        x["id"] = pd.to_numeric(x["id"], errors="coerce")
    t = ir.merge(zb[["id", "z_best", "z_best_s", "use_phot", "l68", "u68"]], on="id").merge(
        fo[["id", "lmass", "lssfr", "Av"]], on="id").merge(rf[["id", "z_spec", "UV", "VJ", "ur"]], on="id")
    t["field"] = fld
    frames.append(t)
h = pd.concat(frames, ignore_index=True)
h = h[(h["z_best"] > 0) & np.isfinite(h["lmass"]) & (h["lmass"] > 0)]
icpt = np.select([h["z_best"] < 0.5, h["z_best"] < 1.0], [0.69, 0.59], 0.49)
q = (h["UV"] > 1.3) & (h["VJ"] < 1.6) & (h["UV"] > 0.88 * h["VJ"] + icpt)
h["uvj"] = np.where(q, "quiescent", "starforming")
C = h["ur"] - 0.5 - 0.15 * h["lmass"]
h["yao_C"] = C
h["yao_class"] = np.select([C > 0.1, C >= -0.1], ["red", "green"], "blue")
h.loc[~np.isfinite(C), "yao_class"] = "unknown"
h.to_csv(out, index=False)
print(len(h), h.groupby("field").size().to_dict(), h["uvj"].value_counts().to_dict(),
      h["yao_class"].value_counts().to_dict(), "use_phot=1:", int((h["use_phot"] == 1).sum()))
