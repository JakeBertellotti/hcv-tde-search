# ztf_training: tdescore on public data

The ZTF TDE classifier [tdescore](https://github.com/robertdstein/tdescore) is retrained on public data. tdescore itself is not included.
Install it, and set `TDESCORE_DATA` to its data folder.

1. `fetch_fink_alerts.py`: downloads each source's ZTF alerts from Fink. See `DOWNLOAD_INSTRUCTIONS.md`.
2. `crossmatch.py`: host crossmatches. Pan-STARRS (MAST), Gaia DR3 (MAST) and CatWISE2020 (IRSA) are written into tdescore's caches.
   Usage: `table | gaia | catwise | ps1 CHUNK NCHUNK`. Set `BTS_SOURCES` and `BTS_ALL` for `table`.
3. `run_lc.py N` and `run_sncosmo.py N`: tdescore light-curve features and SN fits, on N processes.
4. `train_public.py OUT_DIR [N_ITER]`: tdescore's own train_classifier on the nuclear sample (PS1-STRM features dropped).
   `train_with_missing.py` is a variant that keeps sources with missing features.

## tns_retrain/: adding TNS labels
- `../tns_extra_sources.py`: builds the list of extra classified ZTF transients from TNS. It needs your TNS bot credentials on the command line.
- `prepare_tns.py`: labels from the public TNS table, alert conversion, and the merge with BTS, all into a copy of the data folder.
- Then rerun steps 2-4 from this folder (`run_lc.py` puts TDEs first).
- Result (README.md): on the same 769 BTS objects, PR area rises from 0.715 to 0.880, recall from 0.67 to 0.81, and precision from 0.78 to 0.85.
