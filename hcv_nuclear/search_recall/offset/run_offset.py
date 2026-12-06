"""
OFFSET-TEST COPY of run_nuclear.py: same, but (1) stamps are kept, and (2) the cutouts of the first KEEP_N objects
with <= 80 images are kept in WORKDIR/keep/<MatchID>/ for the injection test (env KEEP_N, default 0).

Aligned nuclear difference photometry for many HCV objects, streaming:
per object fetch HSC detailed photometry (image list), download 300-px public HLA cutouts,
run diffphot.py, keep the photometry table, delete the cutouts.

usage: python run_offset.py IDS.csv WORKDIR [MAX_IMAGES]
Outputs WORKDIR/phot/<MatchID>.csv and WORKDIR/done.txt (resumable).
"""
import io, os, shutil, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

ids_csv, work = sys.argv[1], sys.argv[2]
MAX_IMG = int(sys.argv[3]) if len(sys.argv) > 3 else 200
HERE = os.path.dirname(os.path.abspath(__file__))
DIFF = os.path.join(HERE, "..", "..", "..", "hst_images", "diffphot.py")
KEEP_N = int(os.environ.get("KEEP_N", 0))
COLS = ("MatchID,ImageID,Det,StartMJD,Filter,Instrument,Detector,MagAper2,MagAuto,FluxAper2,CI,Flags,"
        "MatchRA,MatchDec,SourceRA,SourceDec,ExposureTime,ImageName")
os.makedirs(f"{work}/phot", exist_ok=True)
os.makedirs(f"{work}/det", exist_ok=True)
done_f = f"{work}/done.txt"
done = set(open(done_f).read().split()) if os.path.exists(done_f) else set()


def fetch(url, binary=False, tries=4, timeout=120):
    for a in range(tries):
        try:
            d = urllib.request.urlopen(url, timeout=timeout).read()
            return d if binary else d.decode()
        except Exception:
            time.sleep(4 * (a + 1))
    return None


def cutout(args):
    name, ra, dec, path = args
    if os.path.exists(path) and os.path.getsize(path) > 2880:
        return True
    d = fetch(f"https://hla.stsci.edu/cgi-bin/fitscut.cgi?red={name}&RA={ra:.7f}&Dec={dec:.7f}&Size=300&format=fits",
              binary=True, tries=3)
    if d and d[:6] == b"SIMPLE":
        open(path, "wb").write(d)
        return True
    return False


def one(mid):
    txt = fetch(f"https://catalogs.mast.stsci.edu/api/v0.1/hsc/v3/detailed.csv?MatchID={mid}&columns=[{COLS}]&pagesize=5000")
    if not txt:
        return "detailed failed"
    det = pd.read_csv(io.StringIO(txt))
    if det.empty:
        return "no detailed rows"
    det_path = f"{work}/det/{mid}.csv"
    det.to_csv(det_path, index=False)
    imgs = det.groupby("ImageName").agg(ra=("MatchRA", "first"), dec=("MatchDec", "first")).reset_index()
    if len(imgs) > MAX_IMG:
        return f"skipped: {len(imgs)} images"
    cdir = f"{work}/cut/{mid}"
    os.makedirs(cdir, exist_ok=True)
    with ThreadPoolExecutor(4) as ex:
        ok = list(ex.map(cutout, [(r.ImageName, r.ra, r.dec, f"{cdir}/{r.ImageName}.fits") for r in imgs.itertuples()]))
    odir = f"{work}/out/{mid}"
    r = subprocess.run([sys.executable, DIFF, det_path, f"{work}/cut", odir, str(mid)], capture_output=True, text=True,
                       env=dict(os.environ, DIFFPHOT_NO_PNG="1", DIFFPHOT_SAVE_FITS="1"))
    kept = len(os.listdir(f"{work}/keep")) if os.path.isdir(f"{work}/keep") else 0
    if kept < KEEP_N and len(imgs) <= 80 and r.returncode == 0:
        os.makedirs(f"{work}/keep", exist_ok=True)
        shutil.copytree(cdir, f"{work}/keep/{mid}", dirs_exist_ok=True); shutil.copy(det_path, f"{work}/keep/{mid}/detailed.csv")
    shutil.rmtree(cdir, ignore_errors=True)
    if r.returncode != 0 or not os.path.exists(f"{odir}/diffphot.csv"):
        return f"diffphot failed ({sum(ok)}/{len(ok)} cutouts): {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else ''}"
    shutil.move(f"{odir}/diffphot.csv", f"{work}/phot/{mid}.csv")
    if os.path.isdir(f"{odir}/stamps"):
        os.makedirs(f"{work}/stamps", exist_ok=True)
        shutil.move(f"{odir}/stamps", f"{work}/stamps/{mid}")
    shutil.rmtree(odir, ignore_errors=True)
    return f"ok ({sum(ok)}/{len(ok)} cutouts)"


ids = [str(i) for i in pd.read_csv(ids_csv)["MatchID"].astype(int)]
todo = [i for i in ids if i not in done]
print(f"{len(ids)} objects, {len(todo)} to do", flush=True)
with open(done_f, "a") as fd, open(f"{work}/log.tsv", "a") as fl:
    for n, mid in enumerate(todo):
        t0 = time.time()
        try:
            status = one(int(mid))
        except Exception as e:  # noqa
            status = f"error: {e}"
        fl.write(f"{mid}\t{status}\t{time.time() - t0:.0f}s\n"); fl.flush()
        fd.write(mid + "\n"); fd.flush()
        if n % 20 == 0:
            print(n, mid, status, f"{time.time() - t0:.0f}s", flush=True)
