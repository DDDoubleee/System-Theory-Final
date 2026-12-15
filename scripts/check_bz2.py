import bz2
import glob
import json
import os
from multiprocessing import Pool

ROOT = os.path.expanduser("~/data_grid2op/l2rpn_neurips_2020_track1_small/chronics")
SPLIT = os.path.expanduser("~/l2rpn/system-theory/final/splits/bus36-MO-v0.json")


def check(path):
    try:
        with bz2.open(path, "rb") as f:
            while f.read(1 << 20):
                pass
        return None
    except Exception as e:
        return (path, type(e).__name__)


if __name__ == "__main__":
    files = sorted(glob.glob(ROOT + "/*/*.bz2"))
    with Pool(4) as pool:
        res = [r for r in pool.imap_unordered(check, files, chunksize=8) if r]
    bad = sorted({os.path.basename(os.path.dirname(p)) for p, _ in res})
    print("files checked:", len(files), "| bad files:", len(res), "| bad scenarios:", len(bad))
    split = json.load(open(SPLIT))
    for k in ("train", "val", "test"):
        s = set(split[k])
        print(k, "-> bad scenarios:", len(s & set(bad)), "of", len(s))
    print("error types:", sorted({e for _, e in res}))
    print("first bad scenarios:", bad[:10])