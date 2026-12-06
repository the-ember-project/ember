"""Analyse bbh-selftrain: python analyze.py [outdir]. Per seed: held-out gain (strict, lenient) for T, L, pooled; cap hits; per task."""
import json, math, os, sys
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output")

def sign_p(f, b):
    n = f + b
    if n == 0: return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(f, b) + 1)) / 2 ** n)

def load(arm):
    p = os.path.join(D, f"eval_{arm}.jsonl")
    return {r["uid"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else None

B = load("BASE")
fams = {"T": lambda t: t.startswith("tracking"), "L": lambda t: t.startswith("logical"), "ALL": lambda t: True}
def acc(R, sel, sc): return 100 * sum(R[u][sc] == R[u]["gold"] for u in sel) / max(1, len(sel))
for split in ("held", "train"):
    print(f"\n=== split {split} ({'confirmatory' if split == 'held' else 'exploratory'}) ===")
    for fam, f in fams.items():
        sel = [u for u, r in B.items() if r["split"] == split and f(r["task"])]
        cap = lambda R: 100 * sum(R[u]["ntok"] >= 510 for u in sel) / len(sel)
        unp = 100 * sum(B[u]["strict"] is None for u in sel) / len(sel)
        print(f"[{fam}] n={len(sel)} BASE strict {acc(B, sel, 'strict'):.1f} lenient {acc(B, sel, 'lenient'):.1f} unparsed {unp:.1f}% cap {cap(B):.1f}%")
        for arm in ("S1", "S2"):
            R = load(arm)
            if R is None: continue
            out = []
            for sc in ("strict", "lenient"):
                fx = sum(R[u][sc] == R[u]["gold"] and B[u][sc] != B[u]["gold"] for u in sel)
                br = sum(R[u][sc] != R[u]["gold"] and B[u][sc] == B[u]["gold"] for u in sel)
                out.append(f"{sc} {acc(R, sel, sc):.1f} ({acc(R, sel, sc) - acc(B, sel, sc):+.2f}, {fx}/{br}, p={sign_p(fx, br):.4f})")
            print(f"   {arm}: " + " | ".join(out) + f" | cap {cap(R):.1f}% | tok/q {sum(R[u]['ntok'] for u in sel)/len(sel):.0f} vs {sum(B[u]['ntok'] for u in sel)/len(sel):.0f}")
    if split == "held":
        print("per task (held, strict): BASE / S1 / S2")
        for t in sorted({r["task"] for r in B.values()}):
            sel = [u for u, r in B.items() if r["split"] == split and r["task"] == t]
            print(f"  {t:42s} " + " / ".join(f"{acc(R, sel, 'strict'):.1f}" for R in [B] + [x for x in (load('S1'), load('S2')) if x]))
for fn in ("gen_stats.json", "train_log_S1.json", "train_log_S2.json"):
    p = os.path.join(D, fn)
    if os.path.exists(p): print(fn, open(p).read().replace("\n", "")[:600])
