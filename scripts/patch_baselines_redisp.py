"""Make baselines.py also report how much redispatch the agent used.
Adds per-chronic redisp_mw (sum of |MW| requested) and redisp_cost (sum of |MW| * $/MWh, a relative proxy),
and their means in the summary. Usage: python patch_baselines_redisp.py <path to baselines.py>"""
import sys
p = sys.argv[1]
s = open(p).read()
assert "redisp_mw" not in s, "already patched"
def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)
rep("    steps = n_actions = n_overload = n_sim = 0\n", "    steps = n_actions = n_overload = n_sim = 0\n    redisp_mw = redisp_cost = 0.0\n")
rep("        if act != noop:\n            n_actions += 1\n",
    "        if act != noop:\n            n_actions += 1\n"
    "        rd = np.abs(np.asarray(act.redispatch, dtype=float))\n"
    "        redisp_mw += float(rd.sum())\n"
    "        redisp_cost += float((rd * env.gen_cost_per_MW).sum())\n")
rep('        "n_simulate": n_sim,\n', '        "n_simulate": n_sim,\n        "redisp_mw": round(redisp_mw, 2),\n        "redisp_cost": round(redisp_cost, 2),\n')
rep('        "mean_actions": float(np.mean([r["n_actions"] for r in results])),\n',
    '        "mean_actions": float(np.mean([r["n_actions"] for r in results])),\n'
    '        "mean_redisp_mw": float(np.mean([r["redisp_mw"] for r in results])),\n'
    '        "mean_redisp_cost": float(np.mean([r["redisp_cost"] for r in results])),\n')
open(p, "w").write(s)
print("done")