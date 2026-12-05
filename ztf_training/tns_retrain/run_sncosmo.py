import os
import logging, sys, warnings, contextlib, io
from multiprocessing import Pool
import pandas as pd
warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.ERROR)
import matplotlib; matplotlib.use("Agg")
from tdescore.sncosmo.run_sncosmo import sncosmo_fit, get_sncosmo_path

def work(s):
    if get_sncosmo_path(s).exists():
        return s, "ok"
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            sncosmo_fit(s, create_plot=False)
        return s, "ok"
    except Exception as e:
        return s, f"error {type(e).__name__}: {str(e)[:100]}"

if __name__ == "__main__":
    src = pd.read_json(os.environ["TDESCORE_DATA"] + "/raw_sources.json")
    names = src[src["distnr"].astype(float) < 1.0]["ztf_name"].tolist()
    with Pool(int(sys.argv[1])) as pool:
        for i, (s, msg) in enumerate(pool.imap_unordered(work, names, chunksize=4), 1):
            if msg != "ok" or i % 200 == 0:
                print(i, s, msg, flush=True)
    print("done", len(names))
