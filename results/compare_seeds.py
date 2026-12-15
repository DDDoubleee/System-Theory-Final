"""Seed 0 vs seed 1 summary + key paired comparisons. Run inside final/results:
    python compare_seeds.py"""
import glob, json
import numpy as np

# label -> {seed: id inside file name}
CFG = {
    "PPO 1M thr0.85":      {0: "1796127351_19245", 1: "1796910912_42989"},
    "PPO-macro 300k thr0.85": {0: "1796317363_48717", 1: "1796934771_5134"},
    "DQN 300k thr0.85":    {0: "1796296202_21754", 1: "1796927979_42524"},
    "Dueling+Double 300k thr0.85": {0: "1796303054_23076", 1: "1796943400_40659"},
}
MODES = [("純策略", "_{id}_test.json"),
         ("模擬輔助", "_{id}_top209_stop0.9_test.json"),
         ("+再調度", "_{id}_top209_stop0.9_rd2_test.json")]

def find(pat):
    h = sorted(glob.glob("*" + pat)); return h[0] if h else None

def load(path):
    if not path: return None
    d = json.load(open(path))
    return {r["chronic"]: r["survival"] for r in d["per_chronic"]}

def ms(v):
    if v is None: return None
    a = np.array(list(v.values())); return a.mean(), 1.96 * a.std(ddof=1) / np.sqrt(len(a)), float(np.median(a))

print("=== 各 seed 的平均存活率（Mean±ci95 / Median）與兩個 seed 的平均 ===")
for mname, pat in MODES:
    print(f"\n--- {mname} ---")
    print(f"{'方法':<30}{'seed0':<24}{'seed1':<24}{'兩 seed 平均':<12}{'差距'}")
    for lab, ids in CFG.items():
        st = {s: ms(load(find(pat.format(id=i)))) for s, i in ids.items()}
        if all(v is None for v in st.values()): continue
        f = lambda x: "-" if x is None else f"{x[0]:.3f}±{x[1]:.3f} / {x[2]:.3f}"
        both = all(v is not None for v in st.values())
        avg = f"{(st[0][0]+st[1][0])/2:.3f}" if both else "-"
        gap = f"{abs(st[0][0]-st[1][0]):.3f}" if both else "-"
        print(f"{lab:<30}{f(st[0]):<24}{f(st[1]):<24}{avg:<12}{gap}")

def paired(title, a_stem, b_stem):
    A, B = load(find(a_stem)), load(find(b_stem))
    if A is None or B is None: print(f"{title}: 缺檔"); return
    c = sorted(set(A) & set(B)); d = np.array([A[k] - B[k] for k in c])
    ci = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    sig = "顯著" if abs(d.mean()) > ci else "不顯著"
    print(f"{title:<46}{d.mean():+.3f} ± {ci:.3f}  {int((d>1e-9).sum())}勝{int((d<-1e-9).sum())}負{int((abs(d)<=1e-9).sum())}平  {sig}")

print("\n=== 配對比較（前者 − 後者）===")
for s in (0, 1):
    P = CFG["PPO 1M thr0.85"][s]; M = CFG["PPO-macro 300k thr0.85"][s]
    D = CFG["DQN 300k thr0.85"][s]; DD = CFG["Dueling+Double 300k thr0.85"][s]
    print(f"\n[seed {s}]")
    if s == 1 or True:
        paired("PPO 再調度 − 模擬輔助", f"_{P}_top209_stop0.9_rd2_test.json", f"_{P}_top209_stop0.9_test.json")
    paired("Dueling+Double − DQN（模擬輔助）", f"_{DD}_top209_stop0.9_test.json", f"_{D}_top209_stop0.9_test.json")
    paired("Dueling+Double − DQN（純策略）", f"_{DD}_test.json", f"_{D}_test.json")
    paired("PPO-macro − DQN（300k，模擬輔助）", f"_{M}_top209_stop0.9_test.json", f"_{D}_top209_stop0.9_test.json")
    paired("PPO 1M − DQN 300k（步數不同，僅供參考）", f"_{P}_top209_stop0.9_test.json", f"_{D}_top209_stop0.9_test.json")
print("\n說明：差異的 ±ci95 若涵蓋 0 即不顯著；ci95 只含 58 個情境的抽樣誤差。")