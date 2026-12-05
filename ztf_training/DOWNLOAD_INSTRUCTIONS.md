# Downloading the ZTF training data on your PC

## Files
- `bts_classified_sources.csv`: 7,379 spectroscopically classified ZTF
  transients from the Bright Transient Survey (40 TDEs, 118 AGN, the rest SNe
  and other classes). TDEs are listed first.
- `fetch_fink_alerts.py`: downloads each source's public ZTF alerts from the
  Fink broker, in the format tdescore reads.

## Steps
1. Put both files in the same folder, open a terminal there, and activate the
   environment where you installed tdescore (or any Python with `pandas` and
   `requests`):

       conda activate tdescore

2. Quick test with 20 sources (all TDEs, takes about a minute):

       python fetch_fink_alerts.py --limit 20

   Check that it prints a row count for each source, and that there is
   **no** "WARNING: these fields were not returned" line at the end.

3. Full download (expect a few hours; it can run unattended):

       python fetch_fink_alerts.py

   You can stop it with Ctrl+C and rerun it any time: it resumes where it
   left off. Rerunning also retries any that failed.

4. Upload `fink_alerts.zip` (created next to the script) to the chat.

## Optional: extra TDEs from the literature
Copy the sample tables (ZTF names, IAU names, redshifts) from these papers
and paste them into the chat:
- Yao et al. 2023, arXiv:2303.06523 (33 TDEs)
- Hammerstein et al. 2023, arXiv:2203.01461 (ZTF-I, 30 TDEs)

## Known limitation
Fink started processing ZTF alerts in late 2019, so sources first detected
in 2018 to 2019 (names starting ZTF18/ZTF19) may have incomplete light curves.
I'll flag those when the data comes back.

---

# Step 2: extra classified transients from TNS

## One-time setup (free)
1. Create an account at https://www.wis-tns.org (Register, top right).
2. Logged in, open your profile menu, choose **Bots**, and add a bot (any
   name, e.g. `tdescore_download`). TNS then shows the bot's **ID** (a number),
   **name**, and **API key**. Keep the API key private.

## Run (in the TDEscore folder, with the new scripts)
1. Make the list of extra sources (one download, about a minute):

       python tns_extra_sources.py --tns-id <BOT ID> --bot-name <BOT NAME> --api-key <API KEY>

   It prints how many extra sources and TDEs it found.

2. Download their Fink alerts (resumable, like before; can take a few hours):

       python fetch_fink_alerts.py --sources tns_extra_sources.csv

3. Upload `fink_alerts_tns_extra_sources.zip` and `tns_extra_sources.csv`.
