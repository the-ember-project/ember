"""bbh-solver-pilot analysis: per-task greedy acc/unparsed (C, P, D, H), maj@4 and own-vote label precision/coverage (P, H),
and the README's Q1-Q3. Usage: python analyze.py [outdir]"""
import gzip, json, os, sys
from collections import Counter
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output", "out")
L = lambda f: [json.loads(l) for l in gzip.open(os.path.join(D, f + ".jsonl.gz"), "rt")]
rows = {k: L(k) for k in ("C", "Pg", "Dg", "Hg", "Ps", "Hs") if os.path.exists(os.path.join(D, k + ".jsonl.gz"))}
tasks = list(dict.fromkeys(r["task"] for r in rows["C"]))
def ans(k, r): return r["ans"] if k == "C" else r["pal"][0]
acc, out = {}, []
out.append("task | " + " | ".join(f"{k} acc/unp" for k in ("C", "Pg", "Dg", "Hg")) + " | Pmaj4 | Hmaj4 | H lab prec/cov (>=3/4 votes)")
for t in tasks:
    cells = []
    for k in ("C", "Pg", "Dg", "Hg"):
        rs = [r for r in rows[k] if r["task"] == t]; a = [ans(k, r) for r in rs]
        acc[k, t] = 100 * sum(x == r["gold"] for x, r in zip(a, rs)) / len(rs)
        cells.append(f"{acc[k, t]:.1f}/{100 * sum(x is None for x in a) / len(rs):.0f}")
    for k in ("Ps", "Hs"):
        rs = [r for r in rows[k] if r["task"] == t]; c = 0; lab = []
        for r in rs:
            v = Counter(x for x in r["pal"] if x)
            m = v.most_common(1)[0] if v else (None, 0)
            c += m[0] == r["gold"]
            if m[1] >= 3: lab.append(m[0] == r["gold"])
        acc[k, t] = 100 * c / len(rs)
        if k == "Hs": prec = (100 * sum(lab) / len(lab) if lab else float("nan"), 100 * len(lab) / len(rs))
    out.append(f"{t[:28]:28s} | " + " | ".join(cells) + f" | {acc['Ps', t]:.1f} | {acc['Hs', t]:.1f} | {prec[0]:.0f}/{prec[1]:.0f}")
mac = {k: sum(acc[k, t] for t in tasks) / len(tasks) for k in ("C", "Pg", "Dg", "Hg", "Ps", "Hs")}
out.append("macro: " + ", ".join(f"{k} {v:.1f}" for k, v in mac.items()))
n10 = sum(acc["Hg", t] - acc["Pg", t] >= 10 for t in tasks)
out.append(f"Q1 H-P >= +10 on {n10}/6 tasks (need >=3): {'PASS' if n10 >= 3 else 'FAIL'}; per task " + ", ".join(f"{acc['Hg', t] - acc['Pg', t]:+.1f}" for t in tasks))
out.append(f"Q2 H-D macro {mac['Hg'] - mac['Dg']:+.1f} (need >=+5): {'PASS' if mac['Hg'] - mac['Dg'] >= 5 else 'FAIL'}")
out.append(f"Q3 H-C macro {mac['Hg'] - mac['C']:+.1f} (need >=+5): {'PASS' if mac['Hg'] - mac['C'] >= 5 else 'FAIL'}")
print("\n".join(out))
if len(sys.argv) <= 1: open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.txt"), "w").write("\n".join(out) + "\n")
