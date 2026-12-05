# Expected number of TDEs in the Hubble Catalog of Variables (CANDELS fields)

Script: `hcv_nuclear/tde_yield.py`. Inputs: the full HCV (every tested light curve, flagged or not) for
GOODS-N, GOODS-S, COSMOS, AEGIS and UDS from MAST; 3D-HST v4.1.5 redshifts and masses.

| Quantity | Value |
|---|---|
| HCV-tested sources in the 5 fields | 43,249 |
| ...that are 3D-HST galaxy nuclei (≤0.3″, 0.05<z<4) | 23,891 |
| Mass-weighted rest-frame galaxy-years monitored | 67,600 |
| TDEs expected to *occur* in those windows | **2.2** |
| ...that reach ≥2 points at ≥4σ (any selection) | 0.41 |
| ...that HCV's own variability test would flag | **0.26** (0.21–0.30 for threshold 5σ–3σ) |
| ...that HCV flags AND survive our vetting | **0.18** (0.15–0.19) |

The HCV rule was calibrated on the catalogue itself. Recomputed MAD and χ² match the HCV values exactly. The rule is: MAD more than 3.6 robust σ above that of non-variables at the same magnitude (same group and filter), and χ² > 3. It reproduces about 90% of HCV's flags.

The TDE model is a blackbody with T = 2.5×10⁴ K (±0.1 dex). Peak g-band luminosity follows dN/dlogL ∝ L^-1.5 over 10^42.5–10^44.5 erg/s. The light curve has a Gaussian rise (σ ≈ 16 d) and an exponential decline (τ ≈ 40 d), both rest-frame. The rate is 3.2×10⁻⁵ per galaxy per year (Yao+2023), with a host-mass factor applied and time dilation included.

Interpretation:
- **Finding ≥1 real TDE among our candidates has probability 16%**; finding ≥2 has probability 1.4%. Zero secure TDEs, or one ambiguous one (72218730, an X-ray AGN), is exactly what the catalogue should contain.
- **The 95% upper limit on the TDE rate from this search is 5.5×10⁻⁴ per galaxy per year** if none are secure, or 8.6×10⁻⁴ if 72218730 counts. That is about 17–27 times the ZTF rate: not constraining.
- **The main loss is cadence.** Only 19% of TDEs that occur ever get two ≥4σ points. HCV's robust-MAD test then loses a further 35% of those.

Not included:
- redshift evolution of the per-galaxy rate;
- host dust;
- TDEs outside the CANDELS fields.

The rest of the extragalactic HCV is shallower and less densely sampled. Scaling by nuclear-variable counts (714 in total, of which 114 are in 3D-HST) suggests at most about 1–2 for the whole catalogue. This is order-of-magnitude only.

## v2: published inputs (Yao+2023 LF, mass and colour rates; Whitmore+2016 apertures; Bonanos+2019 cleaning; Kochanek 2016)

Figures in brackets give the systematic range: Kochanek redshift decline (low end) to a host-mass cutoff of 10^8.5 M☉ (high end).

| | Number expected |
|---|---|
| TDEs occurring in the monitoring windows | 1.97 [0.50–3.57] |
| Reaching ≥2 points at ≥4σ (any selection) | 0.31 [–0.60] |
| Flagged by HCV (Z = 3.6) | **0.14** [0.04–0.27] |
| Flagged by HCV and found by our pipeline | **0.096** [0.027–0.19] |

- HCV's outlier cleaning removes 28% of the flare points that are above 4σ.
- If there are 0 secure detections, the 95% upper limit on the TDE rate is about 31× the Yao+2023 rate (range 16–110×).

The v1 numbers in the table above are superseded.

## v3: inputs taken from papers (Yao+2023 Table 4, eqs. 5, 16, 21; Karmen+2026 eqs. 2, 4, 6, 13, 17, 20; Kochanek 2016 Sec. 3.4)

These figures supersede v1 and v2. The full table is in `yield_v3_scenarios.csv`.

| Redshift scenario | Occurring | ≥2 points at ≥4σ | Flagged by HCV | Found by our search |
|---|---|---|---|---|
| No evolution | 2.08 | 0.32 | 0.15 | 0.10 |
| Kochanek 2016 BHMF decline | 0.45 | 0.08 | 0.04 | 0.03 |
| Karmen+2026 galaxy factors × BHMF decline | 3.82 | 0.56 | 0.27 | 0.18 |
| Karmen+2026 galaxy factors only (upper bound) | 29.8 | 3.24 | 1.64 | 1.04 |

The "≥2 points at ≥4σ" column is what a dedicated search of every CANDELS galaxy, with no HCV filter, could reach.

Setting the upper limit of the black-hole mass range to 10^7.5 instead of 10^8 M☉ changes these by about 2%.

Two inputs are still placeholders, marked PENDING SOURCE in `tde_yield.py`:
- the encircled energy inside MagAper2;
- the filter pivot wavelengths.

### Rate limits (Gehrels 1986, ApJ 303, 336, Tables 1-2; single-sided)
These limits are relative to the rate assumed in each scenario. Rate limit = Gehrels limit / N_found(scenario).

| Scenario | N_found | 95% upper limit, 0 secure TDEs | 95% upper limit, 1 TDE | 95% lower limit, 1 TDE |
|---|---|---|---|---|
| No evolution | 0.099 | 30× | 48× | 0.52× |
| Karmen+2026 full model | 0.175 | 17× | 27× | 0.29× |
| Karmen galaxy factors only | 1.04 | 2.9× | 4.6× | 0.05× |

The "1 TDE" columns apply only if 72218730 were shown to be a TDE. It is currently an X-ray AGN, so it can't be counted.

## v4 (current): every input cited

This version supersedes v1–v3. The full table, including the mass+colour variant, is in `yield_v4_scenarios.csv`.

Sources for the inputs:
- **Filter pivots and encircled energy:** Bohlin 2016 Tables 5 and 8; WFC3 Instrument Handbook Tables 6.2, 6.8, 7.2 and 7.6. Collected in `data/hst_filters.csv`. WFPC2 is excluded because no calibration source was provided.
- **HCV aperture:** Whitmore+2016 Table 1.
- **HCV cleaning and threshold:** Bonanos+2019 Sec. 3.2 and Sec. 4. The threshold was calibrated on the catalogue.
- **Host galaxies:** 3D-HST use_phot=1 (Skelton+2014); UVJ classes from Williams+2009 eq. 4; colour classes from Yao+2023 eqs. 22–23.
- **TDE luminosity function, light-curve parameters and rate:** Yao+2023 eq. 16, Table 4, eq. 5 and eq. 21.
- **Black-hole mass range, light-curve form and redshift factors:** Karmen+2026 eqs. 2, 4, 6, 13, 17 and 20.
- **BHMF decline:** Kochanek 2016 Sec. 3.4.
- **Confidence limits:** Gehrels 1986 and Feldman & Cousins 1998.

| Scenario (mass-dependent rate) | Occurring | ≥2 points ≥4σ | Flagged by HCV | Found by our search | 95% UL on rate if 0 found |
|---|---|---|---|---|---|
| No evolution | 1.94 | 0.30 | 0.14 | 0.094 | 32× |
| Kochanek BHMF decline | 0.42 | 0.08 | 0.04 | 0.024 | 124× |
| Karmen galaxy factors × BHMF decline | 3.56 | 0.52 | 0.25 | 0.17 | 18× |
| Karmen galaxy factors only (upper bound) | 27.8 | 3.02 | 1.55 | 1.00 | 3.0× |

Notes:
- Adding the colour-dependent rates lowers every number by 25–40%, because most hosts at these redshifts are blue.
- HCV's cleaning step removes 25% of flare points that are above 4σ.
- Our nuclear CI cut costs about 6%.

## v5 (current): GOODS-S offset fix + proof-style derivation
Per-field HSC->3D-HST astrometric offsets are removed before the 0.3" match (GOODS-S: -0.124", +0.271"),
which raises |G| from 22,711 to 27,898. All inputs are cited. The g-band reference-wavelength allowance is 1.055,
the maximum over lambda_g in 4675-4870 A and the 33 Yao+2023 Table 4 temperatures.
Full derivation: `tde_bound_derivation.pdf` (source `.tex`, numbers `proof_numbers.json`,
generated by `proof_numbers.py` and `write_proof.py`).

| Scenario | mu central (Z=3.6) | mu_max bound | N 95% | N 99.73% |
|---|---|---|---|---|
| No evolution | 0.180 | 0.398 | 2 | 3 |
| Kochanek (1+z)^-2.32 | 0.045 | 0.098 | 1 | 2 |
| Karmen galaxy x BHMF | 0.323 | 1.334 | 3 | 5 |
| Karmen galaxy only | 2.000 | 9.302 | 15 | 19 |
Supersedes the earlier "at most 4" statement.

## Whole-HCV extension (transfer from CANDELS)
Scripts: build_donors.py, tde_yield_transfer.py, sample_targets.py, fetch_lc.py, make_workdir.py, uncal_allowance.py.
Each non-CANDELS source borrows (z, M, is-galaxy) from the 50 CANDELS sources nearest in (MeanCorrMag/0.25, CI/0.2)
in the nearest-pivot CANDELS filter, per Monte Carlo draw; everything else as tde_yield.py on its real light curve.
Leave-one-field-out (predict each CANDELS field from the other four), predicted/true flagged: AEGIS 0.95, COSMOS 0.95,
GOODS-N 0.91, GOODS-S 1.06, UDS 0.84; all 0.97. Transfer allowance 1/0.84.
Importance sample: 40,357 of 3,517,922 calibrated-filter sources + 3,000 of 118,688 uncalibrated-only sources
(Horvitz-Thompson weights). Uncalibrated filters: every occurring TDE counted as flagged (x1.25 rate).
Crowded stellar fields (Galactic bulge, M31, LMC, SMC, omega Cen, nearby spirals) have 1,000-10,700 HCV sources per
arcmin^2 vs 62-87 in CANDELS; there the transfer counts stars as galaxies. Totals below INCLUDE CANDELS.
See whole_hcv/whole_summary.json (thresholds 1.5, 2, 3, 5, 10 x CANDELS density, and all fields).

### Whole-HCV, final (3x CANDELS density cut, <= 261 HCV sources per arcmin^2)
Narrow/medium bands and F225W now calibrated (Bohlin 2016 Tables 5, 8; WFC3 IHB Tables 6.2, 6.8, 7.2, 7.6) and simulated;
only WFPC2 remains a worst case (every TDE in a WFPC2 window counted as flagged).
141 HCV fields, 148,803 non-CANDELS sources plus CANDELS. whole_hcv/whole_3x_final.json:
| Scenario | Expected flagged | Bound (CANDELS + other simulated + WFPC2 worst case) | 95% | 99.73% |
| Falling rate | 0.068 +- 0.002 | 0.10 + 0.05 + 0.31 = 0.46 | 2 | 3 |
| Constant | 0.267 +- 0.008 | 0.40 + 0.20 + 0.91 = 1.52 | 4 | 6 |
| Realistic | 0.477 +- 0.014 | 1.33 + 0.66 + 2.48 = 4.48 | 8 | 11 |
| Most extreme | 2.91 +- 0.11 | 9.30 + 4.33 + 14.07 = 27.71 | 37 | 43 |
Crowded fields (bulge, M31, LMC/SMC, omega Cen, nearby spirals) excluded; galaxy_cap.py gives a capped estimate for them.

## v6 (current): WFPC2 calibrated, no-threshold allowance
WFPC2 pivots from the WFPC2 Instrument Handbook v9.0 (Heyer, Biretta et al. 2004) Table 6.1 (system pivot, WF3);
encircled energy in MagAper2 (r = 0.30") bounded by 0.96 = max of Table 6.7 at 0.5" over PC1/WF3 and F218W/F555W/F814W.
Check (whole_hcv/wfpc2_ee_test.json): 0.96 vs 0.80 on all sampled WFPC2 sources gives +2.2 to +5.4 % flagged TDEs in every
scenario/threshold (not monotone source by source because of HCV clipping, so stated as a numerical check).
New worst-case term: light curves with >= 5 points in a calibrated filter but < 30 comparison sources (no HCV threshold) are
counted as always flagged (CANDELS: 176 curves, 131 galaxies; whole sample: 94 curves). Runs: yield6 (CANDELS, 27,965 galaxies),
whole3 (transfer). CANDELS 95% limits: falling 1, constant 1 (P(N<=1) = 0.9504), realistic 3, extreme 13.
Whole HCV (3x density cut, 141 fields): 95% limits 1 / 2 / 5 / 21; 99.73%: 2 / 4 / 8 / 26.
Realistic 95% vs density cut: 1.5x 4, 2x 5, 3x 5, 5x 6, 10x 7.

## v7 (current): rate and recall integrated, sampling error included (marginal_bound.py, hcv_rule_calib.py)
1. Rate: limits use P(N<=n) averaged over Yao+2023 Gamma_0 = 3.2 (+0.8, -0.6) e-5 (split normal; log-normal also run, larger
   limit kept) instead of fixing 4.0e-5. Mass slope -0.41 held fixed (no quoted uncertainty in Yao+2023).
2. Recall: our full detection step run on every real HCV flag (rule_calib_candels.csv, whole_hcv/rule_calib_whole.csv):
   CANDELS 678/829 (nuclei 218/266), whole sample 788/898, WFPC2 pooled 51/70; ACS mag 25-26 only 26/41.
   Each galaxy divided by the recall of its worst simulated light curve's instrument x magnitude bin (bins < 20 flags use the
   instrument's lowest well-measured bin); Beta(k+1/2, n-k+1/2) uncertainty. Effective recall 0.67 (CANDELS), 0.80 (rest),
   vs 0.83 assumed before.
3. Whole-HCV Horvitz-Thompson sum raised by 2 standard errors.
Final 95% (99.73%): CANDELS 1 (2), 2 (3), 3 (5), 14 (20); whole HCV 1 (2), 3 (4), 5 (8), 23 (32).
Realistic whole 95% vs density cut: 1.5x 4, 2x 5, 3x 5, 5x 6, 10x 8. Numbers: marginal_bound.json.
