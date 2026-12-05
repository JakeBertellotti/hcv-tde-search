# hcv_nuclear: the HCV TDE upper limit and the candidate search

## Upper limit, in run order (`pipeline/run_bound.sh` runs all of it)

| Step | Script | Output |
|---|---|---|
| CANDELS data | `pipeline/fetch_candels_hcv.sh`, `pipeline/build_candels_workdir.py` | HCV summary and light curves for the 5 fields (`summary.pkl`, `lc.pkl`) |
| Hosts | `pipeline/fetch_3dhst.sh`, `build_3dhst_hosts.py` | 3D-HST v4.1.5 redshift and stellar mass for each galaxy |
| Untestable curves | `pipeline/skipped_curves.py` | light curves with fewer than 30 peers, so no HCV threshold; counted as always detected |
| CANDELS simulation | `tde_yield.py` | per-galaxy detection probability of a TDE through the HCV rule (`yield6_per_galaxy.csv`) |
| CANDELS bound | `proof_numbers.py` | every number in the derivation (`proof_numbers.json`) |
| Transfer donors | `build_donors.py` | CANDELS light curves with known galaxy, z and mass |
| Transfer test | `tde_yield_transfer.py` with `TR_FIELD_OUT`, `pipeline/lofo_check.py` | leave-one-field-out check; the worst field (0.84) sets the 1/0.84 factor |
| Whole-HCV sample | `pipeline/fetch_hcv_summary_all.sh`, `pipeline/build_summary_all.py`, `sample_targets.py`, `pipeline/make_targets_all.py`, `fetch_lc.py`, `make_workdir.py` | importance sample of non-CANDELS sources with Horvitz-Thompson weights |
| Crowding | `pipeline/group_density.py` | source density per field; the main result keeps fields at <= 3x the densest CANDELS field |
| Whole-HCV simulation | `tde_yield_transfer.py` with `TR_TARGETS` | `whole3_per_source.csv` |
| Untestable allowance | `uncal_allowance.py` with `UA_CURVES` | `skip_allow.csv` |
| Fixed-rate whole bound | `pipeline/whole_3x_final.py` | `whole_3x_final.json` |
| Recall of our HCV rule | `hcv_rule_calib.py` | our detection step re-run on every real HCV flag, by instrument and magnitude |
| **Final limits** | `marginal_bound.py` | rate (Yao+2023) and per-bin recall marginalised, +2 sigma HT error -> `marginal_bound.json` |
| Write-ups | `worked_example.py`, `write_paper.py`, `write_onepager.py`, `write_proof.py` | LaTeX paper, one-pager, theorem-style derivation |

Optional: `galaxy_cap.py` caps each field at a maximum number of galaxy nuclei (an older cross-check), and
`uncal_allowance.py` covers filters with no calibration.

`data/hst_filters.csv` holds the pivot wavelengths and encircled-energy fractions, each with its handbook citation. The WFPC2 values are from IHB v9.0 Tables 6.1 and 6.7.
`data/yao2023_table4.csv` is the Yao+2023 rate table.

## Coverage checks (`coverage_checks/`, separate copies; the main scripts are not modified)

- `faint_tdes/`: TDEs fainter than the Yao+2023 luminosity-function range. Realistic limit +1.
- `unmatched_galaxies/`: CANDELS HCV sources with no 3D-HST match. Realistic limit +1.
- `crowded_fields/`: fields beyond the 3x density cut.

## Candidate search

`select_nuclear.py` selects HCV variables at galaxy nuclei. `run_nuclear.py` and `../hst_images/diffphot.py` do the aligned difference photometry, and
`vet.py` and `nuclear_check.py` handle image-quality and position checks. `fit_models.py` fits the TDE / SN / AGN models, `host_prior.py` and `rank.py` give the ranking,
`xray_check.py` cross-checks X-ray catalogues, and `quicklook.py` and `candidate_mosaic.py` make the figures. `fetch_summary.py` downloads the HSC summary data.

`RESULTS_LOG.md` is the full log of results and versions.
