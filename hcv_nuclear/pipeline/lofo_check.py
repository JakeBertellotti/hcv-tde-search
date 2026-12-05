"""Leave-one-field-out test of the whole-HCV transfer: for each CANDELS field, the transfer (tde_yield_transfer.py with
TR_FIELD_OUT=field, donors from the other four fields) is compared with the direct simulation of that field.
pred/true is 0.97 over all fields; the lowest single field (UDS, 0.84) sets the 1/0.84 transfer factor in the bound.
usage: python lofo_check.py PER_GALAXY.csv LOFO_DIR OUT.json   (LOFO_DIR/lofo_{field}_per_source.csv)"""
import json, sys
import pandas as pd
pg, ld, out = sys.argv[1:4]
R = pd.read_csv(pg); c = R.rate * R.window_d / 365.25 / (1 + R.z)
o = {}
for f in ["aegis", "cosmos", "goodsn", "goodss", "uds"]:
    P = pd.read_csv(f"{ld}/lofo_{f}_per_source.csv"); m = R.field == f
    o[f] = {"true": float((c * R["p_hcv_z3.6"])[m].sum()), "pred": float(P["hcv_none_z3.6"].sum())}
o["all"] = {"true": sum(v["true"] for v in o.values()), "pred": sum(v["pred"] for v in o.values())}
json.dump(o, open(out, "w"), indent=1)
print({k: round(v["pred"] / v["true"], 3) for k, v in o.items()})
