"""Append discretized redispatch actions to a topology action file.
For every redispatchable generator: +ramp, -ramp, +ramp/2, -ramp/2 (ramp = max change per step, MW).
Usage: python make_redisp_actions.py <env name> <base .npy> <out .npy>"""
import sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, ".")
from baselines import make_env

env_name, base_path, out_path = sys.argv[1:4]
env = make_env(env_name)
base = np.load(base_path, allow_pickle=True)
print("base actions:", base.shape)
obs = env.reset()
new, illegal = [], 0
for g in np.flatnonzero(env.gen_redispatchable):
    ramp = float(min(env.gen_max_ramp_up[g], env.gen_max_ramp_down[g]))
    for mw in (ramp, -ramp, ramp / 2, -ramp / 2):
        a = env.action_space({"redispatch": [(int(g), mw)]})
        assert not a.is_ambiguous()[0], (g, mw)
        _, _, d, info = obs.simulate(a)
        illegal += int(d or info.get("is_illegal", False) or bool(info.get("exception")))
        new.append(a.to_vect())
new = np.stack(new).astype(base.dtype)
assert new.shape[1] == base.shape[1], (new.shape, base.shape)
out = np.concatenate([base, new])
np.save(out_path, out)
print(f"added {len(new)} redispatch actions ({illegal} illegal/failing at the first step) -> {out_path} {out.shape}")