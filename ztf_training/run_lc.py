import os
import logging, sys, warnings, contextlib, io
from multiprocessing import Pool
import pandas as pd
warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.ERROR)
from tdescore.lightcurve.analyse import analyse_single

def work(s):
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            analyse_single(s)
        return s, "ok"
    except Exception as e:
        return s, f"error {type(e).__name__}: {str(e)[:100]}"

if __name__ == "__main__":
    src = pd.read_json(os.environ["TDESCORE_DATA"] + "/raw_sources.json")
    names = src[src["distnr"].astype(float) < 1.0]["ztf_name"].tolist()
    # TDEs first so they finish early
    lab = pd.read_csv(os.environ.get("BTS_SOURCES", "bts_classified_sources.csv")).set_index("ZTFID")
    names.sort(key=lambda n: not bool(lab.loc[n, "is_tde"]))
    with Pool(int(sys.argv[1])) as pool:
        for i, (s, msg) in enumerate(pool.imap_unordered(work, names, chunksize=2), 1):
            if msg != "ok" or i % 100 == 0:
                print(i, s, msg, flush=True)
    print("done", len(names))
