# HST-like TDE model: results on the 31 Hubble objects

Files: `results/hubble_scores.csv` (all features and scores), `score_hubble.py`.

## Models (trained on degraded ZTF light curves, cross-validated by object)
| model | objects / TDEs | PR-AUC (per object) | ROC (per object) |
|---|---|---|---|
| colour (blackbody T, L, fade, cooling) | 1341 / 32 | 0.40 | 0.92 |
| single band, without rest wavelength (used) | 2310 / 33 | 0.11 | 0.88 |
| single band with rest wavelength (dropped: a redshift proxy) | 2310 / 33 | 0.17 | 0.85 |

## Hubble scoring
- 6 objects have no redshift and 1 has no flare epoch at 3 sigma or above, so 24 could be scored.
- Colour model: 12 objects. Band fallback: 12 objects.
- In training domain, colour model: 3 objects, all known SNe; all three score 0.00.
- Outside training domain: every high colour score (≥0.5), including both known AGN (0.99, 0.93).
  The reasons are a blackbody pinned at 100,000 K (in training this happens only for TDEs),
  or colours measured in rest-frame UV/IR.
- Band fallback: 3 objects labelled artifacts score 0.40 to 0.69; the known SNe score 0.01 to 0.02.
  Not usable for ranking.

Conclusion: the Hubble objects mostly sit outside what ZTF-trained features can cover.
The model only works for objects at z ≲ 0.3 observed in optical filters (F475W–F850LP).

---

# Version 2: Swift UV-trained model (`uv_lightcurves.py`, `uv_sim.py`, `score_hubble_uv.py`)

## Training data (public, from GitHub)
- **TDEs:** Swift UVOT light curves of 15 TDEs from the Open TDE Catalog
  (astrocatalogs/tde-1980-2025), or from SOUSA where it has the object.
  These are the only public TDEs with Swift light curves; the 139 TNS TDEs have none in SOUSA.
- **SNe:** 366 typed SNe from SOUSA, the Swift supernova archive (pbrown801/SOUSA): Ia, II, IIn, Ibc, SLSN-I/II and others.
  Host-subtracted, single pipeline.
- **Not represented:** AGN. The model separates TDEs from SNe only.

## Simulation
- Each light curve is placed at a redshift drawn from the Hubble objects (±15%),
  the same way for both classes, and observed in a real Hubble object's filter set.
- Hubble epoch counts are used; epochs fainter than AB 26.5 are dropped.
- Only rest wavelengths 2,000–4,400 Å are used. Every source covers this range,
  so wavelength coverage cannot leak source redshift.
- The time-span feature is dropped: Swift monitored TDEs about 5× longer than SNe, a cadence artifact.

## Cross-validation (by object)
| model | objects / TDEs | PR-AUC per object | ROC per object |
|---|---|---|---|
| colour: logT, logL, dlogL/dt, dlogT/dt, rest wave | 309 / 14 | 0.79 | 0.96 |
| single band: peak nuLnu, rest wave, fade rate | 381 / 15 | 0.35 | 0.88 |

Confusers are SLSNe and interacting (IIn) SNe, which are hot and luminous like TDEs.

## Hubble objects (`results_uv/hubble_scores_uv.csv`)
- 15 scored: 4 by colour, 11 by single band.
- 9 have their flare only outside 2,000–4,400 Å rest (low z, or IR filters at z ~ 1): not scorable by this model.
- 6 have no redshift; 1 has no flare at 3σ or above.
- Highest score is 0.29 (100529660, labelled an artifact, single band). Nothing reaches 0.5.
- Known SNe score 0.00 to 0.14. The known AGN scores 0.14 (AGN are not in training).

---

# Version 3: injection test and injection-trained model (`inject.py`, `inject_train.py`)

## Injection-recovery test
Real Swift TDE and SN light curves were added to the real HSC photometry of the 24 objects with redshifts,
using each object's own visits, filters, host level and noise. They were then scored by the unchanged Hubble pipeline.
- **Version 2 model, on the real (already variable) light curves:** ROC 0.60.
  The object's own variability gets mixed into the measurement.
- **Version 2 model, quiet hosts** (object's own variability replaced by noise): ROC 0.68.
  Peak T is recovered without bias but with 0.20 dex scatter; L has 0.44 dex scatter.
  The clean simulation (5% noise) was far too optimistic.

## Fix: train on features measured by the Hubble pipeline itself
Every Swift source (411) was injected into quiet versions of all 24 objects:
12 placements per TDE and 2 per SN, 24,300 injections in total.

| measurement variant | per-injection ROC | per-source ROC |
|---|---|---|
| median baseline, 2σ second filter | 0.75 | 0.85 |
| clipped baseline, 2σ | 0.75 | 0.83 |
| **median baseline, 3σ second filter (adopted)** | **0.78** | 0.83 |
| clipped, 3σ | 0.78 | 0.85 |

At score > 0.5: 53% of TDE sources flagged, 6% of SN sources flagged. The false positives are SLSNe and IIn SNe.
At score > 0.7: 27% of TDEs and 1% of SNe.

## Real objects (`results_inj/hubble_scores_inj.csv`)
Only 2 of the 24 objects have a 3σ two-filter colour in the 2,000–4,400 Å rest window. Both are known SNe:
- 15566305 scores 0.59 (a false positive: hot, 70,000 K, luminous);
- 56366156 scores 0.01.

The other 22: 11 need a colour (flare seen in one filter only), 9 flare only outside the window, 1 has no flare, and 1 is a known SN.

**Main conclusion:** the bottleneck is not the classifier but the Hubble data.
Few objects have a significant two-filter colour, and when they do it is noisy.

---

# Step 2: AGN and artifact classes with long-baseline variability
Scripts: `injection.py`, `inject_train.py`, `train_multiclass.py`, `score_final.py`.
Results: `results_mc/`, with `hubble_scores_final.csv` for the real objects.

## What changed
- **Four classes** on the same quiet Hubble hosts, using real cadences and noise:
  - TDE and SN (Swift light curves);
  - AGN: 300 damped-random-walk AGN (MacLeod et al. 2010 amplitudes and timescales, wavelength dependence included);
  - ARTIFACT: 150 single-visit spikes in one band.
  Only injections whose signal is actually visible (≥2 visits at ≥3σ of noise) are used.
- **Each camera+filter is its own band.** WFPC2 and ACS in the same filter differ by 0.4–1.2 mag in a fixed aperture,
  which faked flares and dips in 16 object-filter pairs, including most objects labelled "single-filter spike".
- **Quiet hosts get occasional bad visits** (±5–15σ, 2%), as seen in the real light curves.
- **Variability features**, which need no colour and no redshift:
  - fraction of visits ≥3σ above and below the host;
  - skewness; number and length of flaring seasons;
  - peak fractional brightening; repeated-dip ratio;
  - von Neumann ratio (correlated drift); long-term trend;
  - whether the peak is confirmed in another band; number of flare visits.

## Cross-validation (by source)
| model | TDE vs rest ROC | transient vs AGN ROC | artifact vs rest ROC |
|---|---|---|---|
| variability only | 0.81 | 0.90 | 0.85 |
| colour + variability | 0.83 | 0.96 | 0.86 |
| single band + variability | 0.82 | 0.93 | 0.87 |

## Check against the real objects with known labels
Each object's class is the largest of p(AGN), p(artifact) and p(TDE)+p(SN).

| true \ predicted | AGN | ARTIFACT | TRANSIENT |
|---|---|---|---|
| AGN (2) | 1 | 0 | 1 |
| ARTIFACT (8, your labels) | 0 | 4 | 4 |
| SN (8) | 1 | 1 | 6 |

- SN vs TDE does **not** transfer: 5 of the 8 known SNe get p(TDE) > p(SN).
  Treat p(TDE) as "transient-like", not as TDE evidence. Classes are balanced in training, so probabilities assume equal priors.
- Separating transients, AGN and artifacts works for roughly 2/3 of the known objects. That makes it useful for triage only.

---

# Real labelled test set from the Hubble Catalog of Variables
Scripts: `../hcv_test/build_testset.py`, `osc_positions.py`, `fetch_hsc.py`. Data: `../hcv_test/data/`.

## Labels
All 84,428 HCV variable candidates from MAST, cross-matched with:
- **Milliquas spectroscopic AGN/quasars (<0.6″):** 102 AGN (median z 1.6).
- **Typed supernovae** in the Open Supernova Catalog or TNS (<1.0″): 13 SNe
  (GOODS, Frontier Fields and others), plus 5 known SNe from the user's own list: 18 in total.
- **HCV expert class 4 ("possible artifact"):** 2,591. A random 150 were used.
- **TDEs:** none known in HCV. SIMBAD/NED and VizieR were unreachable from this environment.

## Step-2 models on the real test set
- 159 of 270 objects have no visit at ≥3σ by our robust-scatter measure, so they were not scored.
  This includes 8 of 18 real SNe and 112 of 150 artifacts.
- Results on the 111 scored objects:

| true \ predicted | AGN | ARTIFACT | TRANSIENT |
|---|---|---|---|
| AGN (63) | 41 | 3 | 19 |
| ARTIFACT (38) | 25 | 8 | 5 |
| SN (10) | 1 | 1 | 8 |

- Accuracy is 51%. ROC: transient vs rest 0.80, artifact 0.76, AGN 0.60. Simulation gave 0.85–0.96.
- SN vs TDE: 6 of 10 real SNe get p(TDE) > p(SN). Confirmed: TDE vs SN does not work on HSC catalogue photometry.

## Lessons
1. Simulated AGN (damped random walk) and simulated artifacts (single spikes) don't match real HCV AGN and expert-flagged artifacts.
   Real artifacts mostly look AGN-like: noisy, repeated variability.
2. The robust-scatter significance misses real variables that HCV detects using its error bars.
   HCV light curves provide CorrMag + MagErr per camera+filter, so they should be used instead.
3. Real labelled examples now exist for AGN and artifacts. They can be trained on directly (by-object CV),
   keeping injected Swift SNe/TDEs only for the transient side.

---

# Real-data triage model: TRANSIENT / AGN / ARTIFACT (`hcv_train.py`, `train_triage.py`)
Results: `results_triage/` (`summary.json`, `user_objects_triage.csv`, `user_objects_peak_check.csv`).

## Changes
1. **HCV light curves instead of HSC "detailed" photometry:** CorrMag + MagErr, split by camera+filter.
   - Errors calibrated on 798 constant extended sources: ×1.21 too small.
   - Heavy tails: 12% of visits beyond 3σ, 6% beyond 5σ, on sources that should be constant.
     This is a catalogue limitation: aperture photometry of galaxy nuclei.
2. **Training on real examples where they exist:**
   - 102 real AGN (Milliquas);
   - 2,401 real HCV expert artifacts, plus 800 single-visit spikes injected into real constant galaxies;
   - transients: Swift TDE/SN light curves injected into the REAL light curves of 861 constant extended
     galaxies, with SEDs extended up to ×4 in wavelength beyond Swift's range.
     (Zero flux outside that range had wrongly taught the model that transients appear in one band only.)
3. **Features:** redshift-free variability features, plus how significant the peak is in another band within 15 days.
4. **Bias fixes found along the way:**
   - Hosts restricted to ≥10 visits made "sparse = artifact" a shortcut. Fixed by allowing hosts with ≥5 visits.
   - The zero-flux extrapolation issue in item 2.

## Results
- **Cross-validation by source:**
  - ROC: transient 0.97, AGN 0.85, artifact 0.93; balanced accuracy 0.75.
  - AGN are mostly confused with artifacts (48 of 102). Some HCV "possible artifacts" are probably real variables.
- **Held-out real SNe** (never trained on):
  - 12 of 18 called transient;
  - data-rich (≥15 visits or ≥2 bands): 10 of 11;
  - sparse single-band: 2 of 7.
- **User's labelled objects:**
  - known SNe 8 of 8 transient; known AGN 2 of 2;
  - user-labelled spike artifacts 8 of 8 artifact.
  - Caveat: these objects informed design choices (the spike class and the second-band feature), so they are not a fully independent test.
    The 18 held-out SNe are the cleaner test, although they were also looked at when diagnosing the cadence bias.

## Image-level check of the short list (hst_images/diffphot.py, results_wide/)

Per-visit public HLA cutouts (15"), difference imaging at the nucleus with a
leave-one-out median reference. Key finding: the HST world coordinates differ
between observing programmes by 0.2-1.1" for the same field (measured from field
sources). Without correcting this, a 0.15" nuclear aperture lands on different parts
of the galaxy in different programmes and produces fake "flares" and "dips" that
line up with programme boundaries. Registration: one shift per programme, from
field-source centroid offsets pooled over all its images (target region masked);
applied only when the offsets agree. Noise = max(ring-aperture scatter, visit-to-visit
scatter at the nucleus).

| HSC | triage | image verdict |
|---|---|---|
| 4366879 | transient 0.64 | not real: brightness steps follow programme boundaries; WCS offset 0.65" (12459) confirmed by field sources; after correction no >=5 sigma multi-band change |
| 51068124 | transient 0.86 | unresolved / likely systematic: only F814W, offset levels by programme, programme shifts not well constrained, bright neighbour 0.15" away |
| 34636494 | transient 0.68 | nothing >= 3 sigma in any band after registration (single-band F160W signal disappears) |
| 96798914 | transient 0.43 | real, point-like, centred nuclear variability, but recurrent: 2003 (3 bands, ~18 sigma, T_rest ~ 7,900 K at z=0.97), 2005 (3 bands, T ~ 5,700 K), 2012, 2014 (F814W 14 sigma twice). Too cool and repeating for a TDE; AGN-like |
| 51105464 | artifact 0.87 | nothing significant: artifact confirmed |
| 73791979 (spike control) | artifact | 29 sigma in F775W only; F850LP in the same visit is 0 sigma: single-band spike, artifact confirmed |
| 15566305 (known SN HST04Cum) | transient | SN is 0.54" off the nucleus, outside the nuclear aperture; not a valid control for nuclear photometry |

## Whole-HCV nuclear search (hcv_nuclear/)

Sample: 84,428 HCV variables -> 11,624 on the extragalactic sky (|b|>20, outside M31, M33,
LMC, SMC, NGC 4258, M101) -> 714 nuclei of galaxies (HSC CI >= 1.4, <= 2 other HCV variables
within 20", Kron radius <= 3"), plus the user's 31 (13 of them pass the cuts).
Photometry: aligned nuclear difference photometry on per-visit public HLA cutouts (724 objects,
all succeeded). Injection test: unbiased flux; 80% recovered at 5-10 sigma, 100% above 10 sigma.
Model comparison (fit_models.py, BIC evidence): CONST, ARTIFACT, AGN (DRW GP), TDE (hot constant
T, t^-5/3), SN (cooling BB). Host prior from 3D-HST (114 objects matched): green x3, quiescent
x1.5, mass Gaussian at 10.1 dex.

Results: 495 of 724 show no image at >= 5 sigma after alignment (most catalogue "variability" of
galaxy nuclei is not real or is below 5 sigma). Of 229 fitted: ARTIFACT 101, AGN 96, TDE 17, SN 15.
Validation on labelled objects: among objects with a >= 3 sigma detection in >= 2 bands, no known
AGN (18) or known artifact (6) is classified TDE; all 4 TDE mis-calls of known AGN/artifacts are
single-band. => only colour-constrained TDE preferences are meaningful.
Colour-constrained TDE-preferred objects: 2.
  51728967 (GOODS-S, z=1.30, quiescent host, 10^10.3 Msun): lnBF 2.2, but on inspection two
    separate single-visit events (2010 F814W 5.7 sigma with IR non-detections consistent with a hot
    source; 2011 IR-only red single visit, likely WFC3/IR persistence). No CDF-S 7Ms X-ray source.
    Weak candidate at best.
  55326000 (M95 / SN2012aw field, no z): lnBF 0.5 - inconclusive.
X-ray: of the top 20, the only X-ray counterparts are the three known AGN (CSC/CDF-S/AEGIS-XD).
Conclusion: no compelling TDE in the HCV nuclear sample with current data.

### v2 rerun (aperture re-centred on the galaxy light peak; dipole / off-centre residuals down-weighted)
724 objects; 103 with an image >= 5 sigma (was 229). Best model: ARTIFACT 53, AGN 40, SN 6, TDE 4.
No known AGN or artifact is called TDE any more (AGN 6/6/0/0, artifacts 1/5/1/0 over AGN/ART/SN/TDE).
Vetting of the TDE-preferred and next objects (images + X-ray):
  72218730 (AEGIS, quiescent 10^10.9 host): clean, centred two-band (F606W+F814W) brightening in 2004, hot fit,
           but a persistent variable Chandra X-ray AGN -> AGN flare.
  21882458: F606W +12 sigma over 10 days, F814W at the same dates null -> bluer than any continuum: systematic.
  25140278: programme-dependent offset at a detector edge, no visible galaxy: systematic.
  69009538: single WFPC2 image in a crowded field: cosmic ray.
  88668427: two same-day F775W exposures, single band, diffuse: weak, unconfirmed.
Conclusion: no credible nuclear TDE. Remaining false positives are dominated by programme-dependent
photometric offsets; next methodological step: per-programme baselines.
