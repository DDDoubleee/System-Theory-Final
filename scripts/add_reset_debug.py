"""Print one line per reset attempt (chronic id, steps, done) when RL_DEBUG=1. Usage: python add_reset_debug.py <RL2Grid dir>"""
import sys, os
p = os.path.join(sys.argv[1], "env/heuristic.py")
s = open(p).read()
assert "[reset-debug]" not in s, "already patched"
old = "            if not self._risk_overflow: done, info, _ = self.apply_actions()\n"
new = old + (
    "            if os.environ.get('RL_DEBUG'):\n"
    "                try: _cid = self.init_env.chronics_handler.get_id()\n"
    "                except Exception: _cid = '?'\n"
    "                print(f\"[reset-debug] pid={os.getpid()} chronic={_cid} t={self.init_env.nb_time_step} done={done} rho={float(self._obs.rho.max()):.2f}\", flush=True)\n")
assert s.count(old) == 1
s = s.replace(old, new)
if "\nimport os" not in s: s = "import os\n" + s
open(p, "w").write(s)
print("done")