"""Build the 'Training time / Mean / Median' table (A3C-paper style) from result JSONs.
Run inside final/results:   python make_table.py
Writes table_bus36.md and table_bus36.csv. Missing files are shown as '-'."""
import glob, json, sys
import numpy as np

# (label, algorithm family, threshold, steps, train hours (None = not recorded), id inside file name)
RUNS = [
    ("DQN",              "value-based",  0.95, "300k", 4.8,  "1796213666_32121"),
    ("Double DQN",       "value-based",  0.95, "300k", 4.7,  "1796231419_31741"),
    ("Dueling DQN",      "value-based",  0.95, "300k", 4.6,  "1796248320_14023"),
    ("Dueling+Double",   "value-based",  0.95, "300k", 5.3,  "1796264930_18301"),
    ("DQN",              "value-based",  0.85, "300k", 1.9,  "1796296202_21754"),
    ("Dueling+Double",   "value-based",  0.85, "300k", 1.8,  "1796303054_23076"),
    ("PPO",              "policy-based", 0.95, "1M",   12.1, "1796051979_36198"),
    ("PPO",              "policy-based", 0.85, "1M",   4.5, "1796127351_19245"),
    ("PPO-macro",        "policy-based", 0.95, "300k", 5.5,  "1796325219_19821"),
    ("PPO-macro",        "policy-based", 0.85, "300k", 2.2,  "1796317363_48717"),
    ("PPO 249 actions",  "policy-based", 0.85, "1M",   4.5,  "1796879749_28320"),
]
MODES = [("pure", "_{id}_test.json"),
         ("sim", "_{id}_top209_stop0.9_test.json"),
         ("sim+rd", "_{id}_top209_stop0.9_rd2_test.json")]
BASE = [("Do-nothing", "mine_donothing_bus36_test.json", "pure"),
        ("Reconnect", "mine_reconnect_bus36_test.json", "pure"),
        ("Greedy-50", "mine_greedy50_bus36_test.json", "sim")]

def stats(path):
    if not path: return None
    d = json.load(open(path))
    s = np.array([r["survival"] for r in d["per_chronic"]], float)
    ci = 1.96 * s.std(ddof=1) / np.sqrt(len(s))
    return s.mean(), ci, float(np.median(s)), len(s)

def find(pattern):
    hits = sorted(glob.glob("*" + pattern))
    return hits[0] if hits else None

def fmt(st):
    return "-" if st is None else f"{st[0]:.3f}±{st[1]:.3f} / {st[2]:.3f}"

rows = []
for label, fam, thr, steps, hrs, rid in RUNS:
    res = {m: stats(find(p.format(id=rid))) for m, p in MODES}
    rows.append((label, fam, thr, steps, hrs, res))

hdr = ["方法", "類型", "門檻", "步數", "訓練時間(h)", "純策略 Mean±ci95 / Median",
       "模擬輔助 Mean±ci95 / Median", "+再調度 Mean±ci95 / Median"]
lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
csv = [",".join(["method", "family", "thr", "steps", "train_h",
                 "pure_mean", "pure_ci", "pure_median", "sim_mean", "sim_ci", "sim_median",
                 "rd_mean", "rd_ci", "rd_median"])]
for label, fam, thr, steps, hrs, res in rows:
    h = "未記錄" if hrs is None else f"{hrs:.1f}"
    lines.append(f"| {label} | {fam} | {thr} | {steps} | {h} | {fmt(res['pure'])} | {fmt(res['sim'])} | {fmt(res['sim+rd'])} |")
    c = [label, fam, str(thr), steps, "" if hrs is None else str(hrs)]
    for m in ("pure", "sim", "sim+rd"):
        st = res[m]
        c += ["", "", ""] if st is None else [f"{st[0]:.4f}", f"{st[1]:.4f}", f"{st[2]:.4f}"]
    csv.append(",".join(c))
for label, f, mode in BASE:
    st = stats(f if glob.glob(f) else None)
    cells = {"pure": "-", "sim": "-", "sim+rd": "-"}
    cells[mode] = fmt(st)
    lines.append(f"| {label}（基準線） | - | - | - | - | {cells['pure']} | {cells['sim']} | {cells['sim+rd']} |")

out = "\n".join(lines)
open("table_bus36.md", "w").write(out + "\n")
open("table_bus36.csv", "w").write("\n".join(csv) + "\n")
print(out)
print("\n已寫入 table_bus36.md / table_bus36.csv")
print("格式：Mean±ci95 / Median（58 個測試情境，seed 0）。'-' = 找不到該結果檔。")