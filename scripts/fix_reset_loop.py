"""Fix: GridOp.reset retries with the SAME seed -> same chronic forever when that chronic ends at t=0.
Retries now drop the seed so another chronic is drawn. Usage: python fix_reset_loop.py <RL2Grid dir>"""
import sys, os
p = os.path.join(sys.argv[1], "env/heuristic.py")
s = open(p).read()
assert "# retry without seed" not in s, "already patched"
old = ("        done = True     # It could happen that an episode ends in the reset step\n"
       "        while done:     # Without this it would not reset and crash on the env.step(...)\n"
       "            _, info = super().reset(**kwargs)  # Reset the underlying scenario\n")
new = ("        done = True     # It could happen that an episode ends in the reset step\n"
       "        first_try = True\n"
       "        while done:     # Without this it would not reset and crash on the env.step(...)\n"
       "            if not first_try: kwargs = {k: v for k, v in kwargs.items() if k != 'seed'}   # retry without seed: a fixed seed would draw the same chronic forever\n"
       "            first_try = False\n"
       "            _, info = super().reset(**kwargs)  # Reset the underlying scenario\n")
assert s.count(old) == 1, "reset block not found"
open(p, "w").write(s.replace(old, new))
print("done")