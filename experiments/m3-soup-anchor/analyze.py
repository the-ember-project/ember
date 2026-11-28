"""Verdicts for m3-soup-anchor from per-question eval files (gpu-output/ or the folder itself)."""
import json, math, os, sys
from collections import Counter
H = os.path.dirname(os.path.abspath(__file__))
D = next((d for d in [os.path.join(H, "gpu-output"), H] if os.path.exists(os.path.join(d, "test_eval_BASE.jsonl"))), None)
if D is None: sys.exit("no results yet")

def load(arm):
    fn = os.path.join(D, f"test_eval_{arm}.jsonl")
    if not os.path.exists(fn): return None
    return {r["idx"]: r for r in map(json.loads, open(fn)) if "idx" in r}

def sign_p(f, b):
    n = f + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(f, b) + 1)) / 2 ** n)

R = {a: load(a) for a in ["BASE", "SOUP", "M1", "M2", "M3", "A1", "A2"]}
R = {a: v for a, v in R.items() if v}
ids = sorted(R["BASE"]); n = len(ids)
acc = {a: 100 * sum(v[i]["correct"] for i in ids) / n for a, v in R.items()}
def pair(x, y="BASE"):
    f = sum(R[x][i]["correct"] and not R[y][i]["correct"] for i in ids); b = sum(R[y][i]["correct"] and not R[x][i]["correct"] for i in ids)
    return dict(diff=round(acc[x] - acc[y], 2), fixed=f, broken=b, p=sign_p(f, b))
print("n =", n)
for a in R:
    tok = sum(R[a][i].get("ntok", 0) for i in ids) / n
    print(f"{a:5s} acc {acc[a]:.2f}  tok/q {tok:.0f}  " + ("" if a == "BASE" else json.dumps(pair(a))))
M = [m for m in ["M1", "M2", "M3"] if m in R]
for m in M: print(f"V0 {m}-BASE {acc[m]-acc['BASE']:+.2f} in [1,6.5]: {'PASS' if 1 <= acc[m]-acc['BASE'] <= 6.5 else 'FAIL'}")
if "SOUP" in R and M:
    mm = sum(acc[m] for m in M) / len(M); d = acc["SOUP"] - mm
    print(f"S1 SOUP - mean(M) = {d:+.2f} (>= +1.0): {'PASS' if d >= 1.0 else 'FAIL'}")
    for m in M: print(f"   SOUP vs {m}: {json.dumps(pair('SOUP', m))}")
    best = max(acc[m] for m in M); print(f"S2 SOUP - best M = {acc['SOUP']-best:+.2f} (>= 0): {'PASS' if acc['SOUP'] >= best else 'FAIL'}")
    p = pair("SOUP"); print(f"S3 SOUP - BASE = {p['diff']:+.2f}, p = {p['p']:.2g} (>= +4, p<.01): {'PASS' if p['diff'] >= 4 and p['p'] < .01 else 'FAIL'}")
if len(M) == 3:
    ens = []
    for i in ids:
        preds = [R[m][i]["pred"] for m in M]
        c = Counter(round(x, 6) for x in preds if x is not None)
        top = max(c.values()) if c else 0
        win = next((round(x, 6) for x in preds if x is not None and c[round(x, 6)] == top), None)
        ens.append(win is not None and any(R[m][i]["correct"] and R[m][i]["pred"] is not None and round(R[m][i]["pred"], 6) == win for m in M))
    print(f"ENS3 (exploratory) acc {100*sum(ens)/n:.2f}")
A = [(a, m) for a, m in [("A1", "M1"), ("A2", "M2")] if a in R and m in R]
if A:
    bA = sum(pair(a)["broken"] for a, _ in A) / len(A); bM = sum(pair(m)["broken"] for _, m in A) / len(A)
    print(f"A1 mean broken ANCH {bA:.1f} vs MIXR {bM:.1f} (ratio {bA/max(bM,1e-9):.2f} <= 0.8): {'PASS' if bA <= 0.8 * bM else 'FAIL'}  (pairs {A})")
    gA = sum(acc[a] for a, _ in A) / len(A); gM = sum(acc[m] for _, m in A) / len(A)
    print(f"A2 mean(A)-mean(M) = {gA-gM:+.2f} (>= +0.5): {'PASS' if gA - gM >= 0.5 else 'FAIL'}")
    for a, m in A: print(f"   {a} vs {m}: {json.dumps(pair(a, m))}")
else: print("A1/A2: not run")
for fn in sorted(os.listdir(D)):
    if fn.startswith("train_stats_A"): s = json.load(open(os.path.join(D, fn))); print(fn, "anchor items", s.get("anchor_items"), "precision", round(s.get("anchor_correct", 0), 3))
