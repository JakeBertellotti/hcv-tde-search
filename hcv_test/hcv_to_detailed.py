"""Convert HCV light curves to the column layout the scoring pipeline uses
(MatchID, StartMJD, Filter, Detector, MagAper2 [= CorrMag], MagErr, CI, D, MatchRA, MatchDec, Det).
usage: python hcv_to_detailed.py HCV_LC.csv POSITIONS.csv(MatchID,ra,dec) OUT.csv"""
import sys

import pandas as pd

lc = pd.read_csv(sys.argv[1])
pos = pd.read_csv(sys.argv[2])
cam_filt = lc["Filter"].str.rsplit("_", n=1, expand=True)
out = pd.DataFrame({"MatchID": lc["MatchID"], "StartMJD": lc["MJD"], "Filter": cam_filt[1],
                    "Detector": cam_filt[0], "MagAper2": lc["CorrMag"], "MagErr": lc["MagErr"],
                    "CI": lc["CI"], "D": lc["D"], "ImageName": lc["ImageName"], "Det": "Y"})
out = out.merge(pos.rename(columns={"ra": "MatchRA", "dec": "MatchDec"}), on="MatchID", how="left")
out.to_csv(sys.argv[3], index=False)
print(len(out), "rows;", out["MatchRA"].isna().mean().round(3), "missing positions")
