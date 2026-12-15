"""Pool the 5 mixes of bus118 into 60 test chronics. Run inside final/results:  python pool_b118.py"""
import glob, json, os, re
import numpy as np

MIXES = ["x1", "x1.5", "x2", "x2.5", "x3"]
MODES = {"純策略": "", "模擬輔助": "_top397_stop0.9", "+再調度": "_top397_stop0.9_rd2"}

DD_ID = "1797177754_46486"   # Dueling+Double DQN on bus118

def pool(prefix, suffix, mid="", idre=r"\d+_\d+"):
    """per-chronic survival over the 5 mixes; None if any mix is missing"""
    out, steps, sims = {}, 0, 0
    for m in MIXES:
        pat = re.compile(rf"^{prefix}_bus118-M_T_\d+_0_H___{idre}{mid}{re.escape(suffix)}_bus118-M-{re.escape(m)}_test\.json$")
        hits = [f for f in glob.glob("*.json") if pat.match(f)]
        if not hits: return None
        d = json.load(open(sorted(hits)[0]))
        for r in d["per_chronic"]:
            out[(m, r["chronic"])] = r["survival"]
            steps += r.get("steps", 0); sims += r.get("n_simulate", 0)
    return out, (sims / steps if steps else float("nan"))

def pool_baseline(stem):
    out = {}
    for m in MIXES:
        f = f"{stem}_bus118-M-{m}_test.json"
        if not os.path.exists(f): return None
        for r in json.load(open(f))["per_chronic"]:
            out[(m, r["chronic"])] = r["survival"]
    return out

def stats(v):
    a = np.array(list(v.values()))
    return a.mean(), 1.96 * a.std(ddof=1) / np.sqrt(len(a)), float(np.median(a)), int((a >= 0.99).sum()), len(a)

R = {}
for name, prefix, mid, idre in [("PPO", "ppo_final_final_PPO", "", r"\d+_\d+"),
                                ("DQN", "dqn_final_DQN", "", rf"(?!{DD_ID})\d+_\d+"),
                                ("D+D", "dqn_final_DQN", "", DD_ID),
                                ("PPO300k", "ppo_PPO", "_step300000", r"\d+_\d+")]:
    for mode, suf in MODES.items():
        if mode == "+再調度" and name == "PPO300k": continue
        p = pool(prefix, suf, mid, idre)
        if p: R[(name, mode)] = p

print("=== bus118 合併結果（5 組 mix，60 個 test 劇本；Mean±ci95 / Median / 全程存活數 / 每步模擬）===")
for (name, mode), (v, sps) in R.items():
    m, ci, med, full, n = stats(v)
    print(f"{name:<5}{mode:<8} n={n}  {m:.3f}±{ci:.3f} / {med:.3f}  全程存活 {full:>2}  每步模擬 {sps:.1f}")
for lab, stem in [("Do-nothing", "baseline_donothing"), ("Greedy-diverse4", "baseline_greedy_diverse4_thr0.85"),
                  ("Greedy-diverse4+rd2", "baseline_greedy_diverse4_thr0.85_rd2")]:
    b = pool_baseline(stem)
    if b:
        m, ci, med, full, n = stats(b); R[(lab, "")] = (b, 0)
        print(f"{lab:<20} n={n}  {m:.3f}±{ci:.3f} / {med:.3f}  全程存活 {full:>2}")

print("\n=== 各 mix 的平均存活率（模擬輔助 / +再調度）===")
for name in ("PPO", "PPO300k", "DQN", "D+D"):
    for mode in ("模擬輔助", "+再調度"):
        if (name, mode) in R:
            v = R[(name, mode)][0]
            print(f"{name:<5}{mode:<8}" + "  ".join(f"{m}: {np.mean([x for (mm, _), x in v.items() if mm == m]):.2f}" for m in MIXES))

def paired(title, a, b):
    if a not in R or b not in R: print(f"{title}: 缺資料"); return
    A, B = R[a][0], R[b][0]; ks = sorted(set(A) & set(B)); d = np.array([A[k] - B[k] for k in ks])
    ci = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    print(f"{title:<44}{d.mean():+.3f} ± {ci:.3f}  {int((d>1e-9).sum())}勝{int((d<-1e-9).sum())}負{int((abs(d)<=1e-9).sum())}平  {'顯著' if abs(d.mean())>ci else '不顯著'}")

print("\n=== 配對比較（前者 − 後者）===")
paired("PPO 模擬輔助 − DQN 模擬輔助", ("PPO", "模擬輔助"), ("DQN", "模擬輔助"))
paired("PPO300k 模擬輔助 − DQN 模擬輔助（同為約 30 萬步）", ("PPO300k", "模擬輔助"), ("DQN", "模擬輔助"))
paired("D+D 模擬輔助 − DQN 模擬輔助", ("D+D", "模擬輔助"), ("DQN", "模擬輔助"))
paired("D+D 純策略 − DQN 純策略", ("D+D", "純策略"), ("DQN", "純策略"))
paired("PPO300k 模擬輔助 − D+D 模擬輔助", ("PPO300k", "模擬輔助"), ("D+D", "模擬輔助"))
paired("PPO300k 純策略 − D+D 純策略", ("PPO300k", "純策略"), ("D+D", "純策略"))
paired("PPO300k 純策略 − DQN 純策略", ("PPO300k", "純策略"), ("DQN", "純策略"))
paired("PPO +再調度 − PPO 模擬輔助", ("PPO", "+再調度"), ("PPO", "模擬輔助"))
paired("PPO 模擬輔助 − Greedy-diverse4", ("PPO", "模擬輔助"), ("Greedy-diverse4", ""))
paired("PPO +再調度 − Greedy-diverse4+rd2", ("PPO", "+再調度"), ("Greedy-diverse4+rd2", ""))
paired("PPO 模擬輔助 − PPO 純策略", ("PPO", "模擬輔助"), ("PPO", "純策略"))
paired("DQN 模擬輔助 − DQN 純策略", ("DQN", "模擬輔助"), ("DQN", "純策略"))
print("\n參考（學長 macro PPO，3 個 seed 平均）：模擬輔助 0.73、+再調度 0.81–0.82、Greedy-diverse4 0.62（Do-nothing 0.23）")