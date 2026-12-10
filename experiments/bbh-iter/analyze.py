"""Analyse bbh-iter: python analyze.py [outdir]. Held-out greedy PAL per arm, sign tests, H1/H2 verdicts as pre-registered."""
import json, math, os, sys, glob
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output")
OC, CO = "object_counting", "reasoning_about_colored_objects"
def sign_p(f, b):
    n = f + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(f, b) + 1)) / 2 ** n)
def load(arm):
    p = os.path.join(D, f"eval_{arm}.jsonl")
    if not os.path.exists(p): return None
    R = {r["uid"]: r for r in map(json.loads, open(p))}
    return {u: r for u, r in R.items() if r["split"] == "held"}
ok = lambda r: r["pal"] == r["gold"]
def acc(A, sel): return 100 * sum(ok(A[u]) for u in sel) / max(1, len(sel))
def cap(A, sel): return 100 * sum(A[u]["ntok"] >= 510 for u in sel) / max(1, len(sel))
def unm(A, sel): return 100 * sum(A[u]["pal"] is None for u in sel) / max(1, len(sel))
def cmp(A, B, la, lb):
    sel = sorted(set(A) & set(B))
    fx = sum(ok(A[u]) and not ok(B[u]) for u in sel); br = sum(ok(B[u]) and not ok(A[u]) for u in sel)
    d = acc(A, sel) - acc(B, sel); valid = cap(A, sel) <= cap(B, sel) + 5
    print(f"  {la} {acc(A, sel):.1f} vs {lb} {acc(B, sel):.1f}: {d:+.1f} ({fx}/{br}, p={sign_p(fx, br):.3g}) n={len(sel)} | "
          f"{la} unm {unm(A, sel):.1f}% cap {cap(A, sel):.1f}% ({'valid' if valid else 'INVALID'}) | {lb} unm {unm(B, sel):.1f}% cap {cap(B, sel):.1f}%")
    return d, valid
def tlog(k):
    p = os.path.join(D, f"train_log_{k}.json")
    if not os.path.exists(p): return None
    L = json.load(open(p)); return L.get("stats", {}).get("pairs", 0), L.get("steps"), L.get("last", [0] * 4)[3]
for f in sorted(glob.glob(os.path.join(D, "gen*_stats.json"))):
    s = json.load(open(f)); print(os.path.basename(f), {t[:8]: {k: round(v, 3) for k, v in x.items()} for t, x in s.items() if x.get("n")})
H = {}
for task, base, chains in ((OC, "BASE_N", ("N1", "N2")), (CO, "BASE_P0", ("F1", "F2"))):
    print(f"\n##### {task}")
    B = {u: r for u, r in (load(base) or {}).items() if r["task"] == task}; V0 = {u: r for u, r in (load("VOTE0") or {}).items() if r["task"] == task}
    if B and V0: cmp(V0, B, "VOTE0", base)
    h1, h2, testable = [], [], True
    for c in chains:
        R1, R2, L, V1 = load(c + "R1"), load(c + "R2"), load(c + "L"), load(c + "VOTE1")
        print(f" chain {c}: train logs R1 {tlog(c + 'R1')} R2 {tlog(c + 'R2')} L {tlog(c + 'L')} (pairs, steps, final margin)")
        if B:
            for k, A in (("R1", R1), ("L", L), ("R2", R2)):
                if A: cmp(A, B, c + k, base)
            if R1 and V0: cmp(R1, V0, c + "R1", "VOTE0")
        if not (R1 and R2 and L and V1): print("  missing arms"); testable = False; continue
        tl = tlog(c + "R2")
        if not tl or tl[0] < 20: print("  R2 <20 pairs: untestable"); testable = False
        d1, v1 = cmp(R2, R1, c + "R2", c + "R1"); d2, v2 = cmp(R2, L, c + "R2", c + "L"); d3, _ = cmp(R2, V1, c + "R2", c + "VOTE1")
        cmp(V1, R1, c + "VOTE1", c + "R1")
        h1.append(d1 >= 1 and d2 >= 1 and v1 and v2); h2.append(abs(d3))
    if testable and len(h1) == 2:
        H["H1_" + task[:8]] = "PASS" if all(h1) else "FAIL"
        H["H2_" + task[:8]] = ("PASS" if sum(h2) / 2 <= 6 else "FAIL") + f" (mean |R2-VOTE1| {sum(h2)/2:.1f})"
    else: H["H1_" + task[:8]] = H["H2_" + task[:8]] = "UNTESTABLE"
print("\nVERDICTS (held-out):", H)
