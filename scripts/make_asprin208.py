import os
import sys

import numpy as np

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
a62 = np.load(os.path.join(src, "submission", "actions62.npy"))
a146 = np.load(os.path.join(src, "submission", "actions146.npy"))
acts = np.concatenate((a62, a146), axis=0).astype(np.float32)

assert acts.shape == (208, 494), acts.shape
assert np.isin(acts, [0.0, 1.0]).all()
assert not np.delete(acts, range(236, 413), axis=1).any(), "unexpected entries outside change_bus"
assert acts.any(axis=1).all(), "an action does nothing"
assert len(np.unique(acts, axis=0)) == 208, "duplicate actions"

rl = np.concatenate((np.zeros((1, acts.shape[1]), dtype=np.float32), acts), axis=0)
np.save(os.path.join(out, "bus36_asprin208.npy"), acts)
np.save(os.path.join(out, "bus36_asprin208_rl.npy"), rl)
print("saved:", acts.shape, rl.shape, "->", out)