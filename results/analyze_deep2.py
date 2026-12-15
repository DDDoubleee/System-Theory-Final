"""Does 'winter chronics are overloaded more' hold? Uses n_overload_steps / steps / max_steps in the result files.
Light CPU (JSON only). Run inside final/results:  python analyze_deep2.py"""
import glob, json
import numpy as np

IDS = ["1796127351_19245", "1796910912_42989", "1796317363_48717", "1796934771_5134",
       "1796296202_21754", "1796927979_42524", "1796303054_23076", "1796943400_40659", "1796051979_36198"]
SIM = "_top209_stop0.9_test.json"
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]

rows = {}  # chronic -> list of dicts
for i in IDS:
    f = sorted(glob.glob(f"*_{i}{SIM}"))
    if not f: continue
    for r in json.load(open(f[0]))["per_chronic"]:
        rows.setdefault(r["chronic"], []).append(r)
print("fields used:", sorted(next(iter(rows.values()))[0].keys()))
need = {"steps", "max_steps", "n_overload_steps"}
assert need <= set(next(iter(rows.values()))[0]), f"missing fields {need}"

def month(c):
    p = c.split("_"); return p[1] if len(p) > 1 else "?"

agg = {}
for c, lst in rows.items():
    steps = np.mean([r["steps"] for r in lst]); mx = lst[0]["max_steps"]
    over = np.mean([r["n_overload_steps"] for r in lst])
    agg[c] = dict(month=month(c), surv=np.mean([r["survival"] for r in lst]), steps=steps, max_steps=mx,
                  over=over, over_rate=over / max(steps, 1))

print("\n=== 1. 逐月：存活率、過載步數比例（過載步數 / 撐過的步數）、早死劇本數 ===")
print(f"{'月份':<11}{'劇本數':>5}{'存活率':>8}{'撐過步數':>9}{'過載比例':>9}{'早死(<0.2)':>11}")
for m in MONTHS:
    v = [a for a in agg.values() if a["month"] == m]
    if not v: continue
    print(f"{m:<11}{len(v):>5}{np.mean([a['surv'] for a in v]):>8.3f}{np.mean([a['steps'] for a in v]):>9.0f}"
          f"{np.mean([a['over_rate'] for a in v]):>9.3f}{sum(a['surv'] < .2 for a in v):>11}")

summer = [a for a in agg.values() if a["month"] in ("may", "june", "july", "august")]
winter = [a for a in agg.values() if a["month"] in ("november", "december", "january", "february", "march")]
print("\n=== 2. 夏季（5–8 月）對冬季（11–3 月）===")
for name, g in [("夏季", summer), ("冬季", winter)]:
    print(f"{name}: {len(g)} 個劇本，存活率 {np.mean([a['surv'] for a in g]):.3f}，"
          f"過載比例 {np.mean([a['over_rate'] for a in g]):.3f}，撐過步數中位數 {np.median([a['steps'] for a in g]):.0f}")

print("\n=== 3. 早死的劇本（平均存活率 < 0.2）死在哪裡 ===")
early = [a for a in agg.values() if a["surv"] < 0.2]
st = np.array([a["steps"] for a in early])
print(f"{len(early)} 個劇本；撐過步數：中位數 {np.median(st):.0f}，最小 {st.min():.0f}，最大 {st.max():.0f}（一天 = 288 步）")
for lo, hi in [(0, 50), (50, 288), (288, 1000), (1000, 10**6)]:
    print(f"  撐過 {lo}–{hi} 步：{int(((st >= lo) & (st < hi)).sum())} 個")

print("\n=== 4. 過載比例與存活率的相關（逐劇本）===")
a = np.array([x["over_rate"] for x in agg.values()]); b = np.array([x["surv"] for x in agg.values()])
print(f"相關係數 {np.corrcoef(a, b)[0, 1]:.2f}")
print("\n解讀：若冬季的過載比例明顯高於夏季，且早死的劇本多半死在前幾百步，就支持『冬季負載高、一開始就接近容量』；"
      "\n若過載比例差不多，就表示冬季難是別的原因（例如維修或攻擊），原本的推測要修正。")