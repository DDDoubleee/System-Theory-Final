import json
import sys

import numpy as np


def load(path):
    d = json.load(open(path))
    return {r["chronic"]: r["survival"] for r in d["per_chronic"]}, d["summary"]


a, sa = load(sys.argv[1])
b, sb = load(sys.argv[2])
common = sorted(set(a) & set(b))
print(f"A: mean {sa['mean_survival']:.3f} +/- {sa['ci95']:.3f} ({len(a)} chronics)")
print(f"B: mean {sb['mean_survival']:.3f} +/- {sb['ci95']:.3f} ({len(b)} chronics)")
d = np.array([a[c] - b[c] for c in common])
ci = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
print(f"common chronics: {len(common)}")
print(f"A - B = {d.mean():+.3f} (+/- {ci:.3f}); A better on {(d > 1e-9).sum()}, B better on {(d < -1e-9).sum()}, tie {(np.abs(d) <= 1e-9).sum()}")