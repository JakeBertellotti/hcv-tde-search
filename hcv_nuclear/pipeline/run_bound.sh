#!/bin/bash
# Full run order of the HCV TDE upper bound, as used for the paper. Run from hcv_nuclear/.
# Edit the three folders below. Each step only needs the outputs of the steps above it.
# Python: numpy, pandas, scipy, astropy (see the top-level README).
set -eu
PY=${PY:-python}
C=${C:-work/candels}     # CANDELS work folder
H=${H:-work/hcvall}      # whole-HCV folder (summary pages; run/ inside)
D=${D:-work/3dhst}       # 3D-HST catalogues
RUN=$H/run; RES=results/tde_yield; mkdir -p $RUN $RES/whole_hcv work/lofo

# ---- 1. data ------------------------------------------------------------------------------------
bash pipeline/fetch_candels_hcv.sh $C              # HCV summary + light curves, 5 CANDELS fields
$PY pipeline/build_candels_workdir.py $C            # -> $C/summary.pkl, $C/lc.pkl
bash pipeline/fetch_3dhst.sh $D
$PY build_3dhst_hosts.py $D $D/hosts_3dhst_v2.csv   # host z, mass for every CANDELS galaxy
bash pipeline/fetch_hcv_summary_all.sh $H           # full HCV summary table
$PY pipeline/build_summary_all.py $H                # -> $H/summary_all.pkl

# ---- 2. CANDELS: direct simulation and deterministic bound ----------------------------------------
$PY pipeline/skipped_curves.py $C                   # light curves with no HCV threshold (P_det = 1 allowance)
$PY tde_yield.py $C $D/hosts_3dhst_v2.csv $C/yield6 200
$PY proof_numbers.py $C yield6 $D/hosts_3dhst_v2.csv $RES/proof_numbers.json

# ---- 3. whole HCV: transfer calibrated on CANDELS ------------------------------------------------
$PY build_donors.py $C $D/hosts_3dhst_v2.csv data/candels_donors.csv
for f in aegis cosmos goodsn goodss uds; do       # leave-one-field-out test of the transfer
  TR_FIELD_OUT=$f $PY tde_yield_transfer.py $C data/candels_donors.csv work/lofo/lofo_$f 100
done
$PY pipeline/lofo_check.py $C/yield6_per_galaxy.csv work/lofo $RES/whole_hcv/lofo.json
$PY sample_targets.py $H/summary_all.pkl $C/summary.pkl work/lofo $RUN 40000 3000
$PY pipeline/make_targets_all.py $RUN
$PY fetch_lc.py $RUN/targets_cal.csv $RUN/targets_uncal.csv $RUN/lc_sample.csv 8
$PY make_workdir.py $H/summary_all.pkl $RUN/lc_sample.csv $RUN
$PY pipeline/group_density.py $H/summary_all.pkl $C/summary.pkl $RUN/group_density.csv
TR_TARGETS=$RUN/targets_all.csv $PY tde_yield_transfer.py $RUN data/candels_donors.csv $RUN/whole3 200
$PY pipeline/skipped_curves.py $RUN
$PY -c "import pandas as pd; c=pd.read_csv('$RUN/skipped_curves.csv'); T=pd.read_csv('$RUN/targets_all.csv'); T[T.MatchID.isin(c.MatchID)].to_csv('$RUN/targets_skip.csv', index=False)"
UA_CURVES=$RUN/skipped_curves.csv $PY uncal_allowance.py $RUN/lc_sample.csv $RUN/targets_skip.csv data/candels_donors.csv $RUN/skip_allow.csv
$PY pipeline/whole_3x_final.py $RUN $RUN/whole3_per_source.csv $RES/proof_numbers.json $RES/whole_hcv/whole_3x_final.json
# optional, older cross-check (per-field galaxy cap; reads whole2_per_source.csv and wfpc2_allow.csv from an earlier run):
# $PY galaxy_cap.py $RUN $C/summary.pkl data/candels_donors.csv $H/summary_all.pkl $RUN/cap_result.json

# ---- 4. recall calibration and final limits (rate + recall marginalised) ---------------------------
$PY -c "import pandas as pd; pd.read_csv('$C/yield6_per_galaxy.csv')[['MatchID']].to_csv('$C/nuclei_ids.csv', index=False)"
$PY hcv_rule_calib.py $C $RES/rule_calib_candels.csv $C/nuclei_ids.csv
$PY -c "import pandas as pd; pd.read_csv('$RUN/targets_all.csv')[['MatchID']].to_csv('$RUN/target_ids.csv', index=False)"
$PY hcv_rule_calib.py $RUN $RES/whole_hcv/rule_calib_whole.csv $RUN/target_ids.csv
$PY marginal_bound.py $C yield6 $RUN whole3 $RES/proof_numbers.json $RES/marginal_bound.json

# ---- 5. write-ups ----------------------------------------------------------------------------------
$PY worked_example.py $C/yield6_per_galaxy.csv $C/lc.pkl $RES/worked_example.json
cd $RES
$PY ../../write_paper.py proof_numbers.json tde_upper_limit_paper.tex worked_example.json whole_hcv/whole_3x_final.json whole_hcv/lofo.json
$PY ../../write_onepager.py proof_numbers.json worked_example.json tde_onepager.tex whole_hcv/whole_3x_final.json
$PY ../../write_proof.py proof_numbers.json tde_bound_derivation.tex
