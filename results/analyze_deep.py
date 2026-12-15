"""Dive-deep analysis using existing result JSONs only (light CPU). Run inside final/results:  python analyze_deep.py"""
import glob, json, collections
import numpy as np

RUNS = {  # label -> id inside the file name
    "PPO1M s0": "1796127351_19245", "PPO1M s1": "1796910912_42989",
    "PPOmacro s0": "1796317363_48717", "PPOmacro s1": "1796934771_5134",
    "DQN s0": "1796296202_21754", "DQN s1": "1796927979_42524",
    "D+D s0": "1796303054_23076", "D+D s1": "1796943400_40659",
    "PPO1M thr0.95": "1796051979_36198",
}
PURE, SIM, RD = "_{id}_test.json", "_{id}_top209_stop0.9_test.json", "_{id}_top209_stop0.9_rd2_test.json"

def find(p):
    h = sorted(glob.glob("*" + p)); return h[0] if h else None
def load(p):
    f = find(p)
    return json.load(open(f)) if f else None
def per(d): return {r["chronic"]: r["survival"] for r in d["per_chronic"]}

# 0. what fields exist (so we know what else can be analysed)
d0 = load(SIM.format(id=RUNS["PPO1M s0"]))
print("per_chronic 欄位:", sorted(d0["per_chronic"][0].keys()))
print("summary 欄位   :", sorted(d0["summary"].keys()))

print("\n=== 1. 排序效率：存活率 vs 每步模擬次數（模擬輔助，越少表示模型排得越準）===")
print(f"{'run':<16}{'存活率':>8}{'模擬/步':>9}{'存活率/每步模擬':>16}")
for lab, i in RUNS.items():
    d = load(SIM.format(id=i))
    if not d: continue
    s, n = d["summary"]["mean_survival"], d["summary"].get("mean_simulate_per_step", float("nan"))
    print(f"{lab:<16}{s:>8.3f}{n:>9.2f}{s/n:>16.3f}")

print("\n=== 2. 情境難度：所有模擬輔助結果並排 ===")
S = {lab: per(d) for lab, i in RUNS.items() if (d := load(SIM.format(id=i)))}
ch = sorted(set.intersection(*[set(v) for v in S.values()]))
M = np.array([[S[l][c] for l in S] for c in ch])          # chronics x runs
avg, best = M.mean(1), M.max(1)
bins = [(0, .1, "幾乎都早死（<0.1）"), (.1, .5, "中等（0.1–0.5）"), (.5, .99, "多半撐住（0.5–0.99）"), (.99, 1.01, "全程存活")]
for lo, hi, name in bins:
    print(f"  {name:<20}{int(((avg>=lo)&(avg<hi)).sum()):>3} 個情境")
print(f"  各 run 平均存活率 {M.mean():.3f}；每個情境取最好的 run（oracle）= {best.mean():.3f}")
C = np.corrcoef(M.T); iu = np.triu_indices(len(S), 1)
print(f"  不同 run 之間逐情境存活率的相關係數：平均 {C[iu].mean():.2f}（越高表示難易度主要由情境決定，而不是方法）")

print("\n=== 3. 再調度救了哪些情境（PPO 100 萬步，每個 seed）===")
for s in ("s0", "s1"):
    i = RUNS[f"PPO1M {s}"]; a, b = per(load(SIM.format(id=i))), per(load(RD.format(id=i)))
    c = sorted(set(a) & set(b)); x = np.array([a[k] for k in c]); y = np.array([b[k] for k in c]); g = y - x
    print(f"  [{s}] 變好 {int((g>0.01).sum())} / 變差 {int((g<-0.01).sum())} / 持平 {int((abs(g)<=0.01).sum())}；"
          f"全程存活（≥0.99）{int((x>=.99).sum())} → {int((y>=.99).sum())} 個；仍早死（<0.2）{int((x<.2).sum())} → {int((y<.2).sum())} 個")
    print(f"       原本就早死（<0.2）的情境，再調度後平均 {x[x<.2].mean():.3f} → {y[x<.2].mean():.3f}")
    worse = [(c[k], round(float(x[k]), 2), round(float(y[k]), 2)) for k in np.argsort(g)[:3] if g[k] < -0.01]
    print(f"       變差最多的 3 個：{worse}")

print("\n=== 4. 季節（情境名稱中的月份）===")
by = collections.defaultdict(list)
for k, c in enumerate(ch):
    parts = c.split("_"); by[parts[1] if len(parts) > 1 else "?"].append(avg[k])
for m, v in sorted(by.items(), key=lambda t: -np.mean(t[1])):
    print(f"  {m:<12}{len(v):>3} 個情境，平均存活率 {np.mean(v):.3f}")

print("\n=== 5. 純策略 vs Reconnect：逐情境相關 ===")
rec = load("mine_reconnect_bus36_test.json")
if rec:
    R = per(rec)
    for lab, i in RUNS.items():
        d = load(PURE.format(id=i))
        if not d: continue
        P = per(d); c = sorted(set(P) & set(R))
        a = np.array([P[k] for k in c]); b = np.array([R[k] for k in c])
        print(f"  {lab:<16}相關 {np.corrcoef(a, b)[0,1]:.2f}   平均差 {np.mean(a-b):+.3f}")