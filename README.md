# Tidal disruption events in the Hubble Catalog of Variables

Code for four linked projects:

1. **Upper limit on the number of TDEs in the HCV** (`hcv_nuclear/`). Simulate TDE flares in every galaxy nucleus that
   the Hubble Catalog of Variables (HCV) monitored in the five CANDELS fields, and run each through the HCV's own variability test.
   Extend the result to the whole catalogue with a transfer calibrated on CANDELS. Turn the expected number into 95% and 99.73% upper limits.
2. **Searching the HCV for TDE candidates** (`hcv_nuclear/`, `hst_images/`, `hst_like/`, `hcv_test/`). Select variables at galaxy nuclei, measure them with
   aligned difference photometry on public Hubble Legacy Archive cutouts, compare TDE / SN / AGN / artefact models, and
   cross-check X-ray catalogues.
3. **A more efficient search for TDEs in the HCV** (`hcv_nuclear/search_recall/`). An outlier-robust flare-template
   search, with its recall measured on the same injected TDEs as the bound, compared with an earlier selection algorithm, and run on
   every HCV light curve in fields <= 3x CANDELS density (182,326 sources). Ranked candidate lists are included.
4. **Retraining the ZTF tdescore classifier** on public data (`ztf_training/`): BTS labels, then BTS + TNS labels.

This repository holds only the code written for these projects. It does not include
[tdescore](https://github.com/robertdstein/tdescore) (Stein et al.), which `ztf_training/` and parts of
`hst_like/` import. Install it separately.

## Layout

| Folder | What it does |
|---|---|
| `hcv_nuclear/` | The TDE upper limit (CANDELS and whole HCV), candidate selection and ranking, and the paper, one-pager and derivation generators. See `hcv_nuclear/README.md`. |
| `hcv_nuclear/pipeline/` | Data download and the steps between the main scripts. `run_bound.sh` runs the whole bound in order. |
| `hcv_nuclear/search_recall/` | The robust search: recall on injected TDEs in CANDELS and the whole HCV, the difference-image offset test, and the search on every in-scope light curve. See its README. |
| `hcv_nuclear/coverage_checks/` | Separate checks, not merged into the main result: TDEs fainter than the luminosity function, CANDELS sources without a galaxy match, and crowded fields. Each folder has a README with its results. |
| `hst_images/` | HLA cutout download, difference-image forced photometry at the nucleus, and the injection-recovery test. |
| `hst_like/` | Hubble-like TDE classifiers trained on ZTF and Swift UV light curves degraded to Hubble sampling and injected into real HSC photometry. Results are in `RESULTS.md`. |
| `hcv_test/` | Labelled real HCV test set: AGN from Milliquas, SNe from TNS and the Open Supernova Catalog. |
| `ztf_training/` | Fink alert download, host crossmatches, tdescore feature runs and training. `tns_retrain/` adds the TNS labels. |

## Main result (in `hcv_nuclear/RESULTS_LOG.md` and the paper)

These are upper limits on the number of TDEs the HCV variability flag would have caught. The rate and the recall of the HCV rule are both marginalised.
Each cell gives the 95% limit, with the 99.73% limit in brackets.

| Redshift evolution of the TDE rate | CANDELS | Whole HCV (fields <= 3x CANDELS density) |
|---|---|---|
| Falls with z (Kochanek 2016) | 1 (2) | 1 (2) |
| Constant | 2 (3) | 3 (4) |
| Karmen et al., realistic | 3 (5) | 5 (8) |
| Karmen et al., most extreme | 14 (20) | 23 (32) |

Every input comes from a cited source: Yao et al. 2023 (rate and luminosity function), Karmen et al. 2026 (evolution),
3D-HST v4.1.5 (hosts), the HST instrument handbooks (pivot wavelengths and aperture corrections, `hcv_nuclear/data/hst_filters.csv`), and
Whitmore et al. 2016 (the HCV method).

## Requirements

Python 3.10+, with numpy, pandas, scipy, astropy, matplotlib, scikit-learn, xgboost, imbalanced-learn, joblib, requests,
astroquery, extinction and sfdmap. The LaTeX write-ups need pdflatex.

Paths are passed as arguments or environment variables. `TDESCORE_DATA` is tdescore's data folder.
`BTS_SOURCES` and `BTS_ALL` are the BTS source lists, and `CANDELS_WD` / `HCV_RUN` are the work folders used by the coverage checks.

## Credentials

`ztf_training/tns_extra_sources.py` needs your own TNS bot ID, bot name and API key, given on the command line.
None are stored in this repository. Never commit them.

## Acknowledgements

The search in `hcv_nuclear/search_recall/` builds on the TDE selection algorithm developed by **Elliot M. Schweitzer**
(Pitzer College) in his senior thesis: Schweitzer, E. M. 2026, "Discovery of Tidal Disruption Event Candidates in the Hubble Catalog of Variables", Pitzer Senior Theses 242, Scholarship @ Claremont (https://scholarship.claremont.edu/pitzer_theses/242). The pairwise rise/fall shape test and pre-filters in
`search_recall/tde_yield_search*.py` (`thesis_shape`, `thesis_select`) are our reimplementation of his method from the
description in the thesis, used to measure its recall and as the starting point for the improved selections. The
algorithm design is his; any errors in the reimplementation are ours.

## License

MIT, for the code in this repository (see [LICENSE](LICENSE)). tdescore, which some scripts import, has its own licence.
