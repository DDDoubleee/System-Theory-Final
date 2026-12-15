"""Make evaluate.py report redispatch usage (same fields as baselines.py): per chronic redisp_mw / redisp_cost,
and mean_redisp_mw / mean_redisp_cost in the summary. Usage: python patch_evaluate_redisp.py <path to evaluate.py>"""
import sys
p = sys.argv[1]
s = open(p).read()
assert "redisp_mw" not in s, "already patched"
def rep(old, new):
    global s
    assert s.count(old) == 1, f"expected exactly one match for: {old!r} (found {s.count(old)})"
    s = s.replace(old, new)
rep("    steps = n_decisions = n_actions = n_overload = n_sim = 0\n",
    "    steps = n_decisions = n_actions = n_overload = n_sim = 0\n    redisp_mw = redisp_cost = 0.0\n")
rep("        obs, _, done, _ = env.step(act)\n",
    "        rd = np.abs(np.asarray(act.redispatch, dtype=float))\n"
    "        redisp_mw += float(rd.sum())\n"
    "        redisp_cost += float((rd * env.gen_cost_per_MW).sum())\n"
    "        obs, _, done, _ = env.step(act)\n")
rep('"n_simulate": n_sim, "seconds": round(time.perf_counter() - t0, 2)}',
    '"n_simulate": n_sim, "redisp_mw": round(redisp_mw, 2), "redisp_cost": round(redisp_cost, 2),\n            "seconds": round(time.perf_counter() - t0, 2)}')
rep('        "mean_actions": float(np.mean([r["n_actions"] for r in results])),\n',
    '        "mean_actions": float(np.mean([r["n_actions"] for r in results])),\n'
    '        "mean_redisp_mw": float(np.mean([r["redisp_mw"] for r in results])),\n'
    '        "mean_redisp_cost": float(np.mean([r["redisp_cost"] for r in results])),\n')
open(p, "w").write(s)
print("done")