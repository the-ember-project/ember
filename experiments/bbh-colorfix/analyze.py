"""Analyse bbh-colorfix: python analyze.py [outdir]. Held-out greedy PAL (fixed parser, as saved); sign tests; validity; VOTE."""
import json, math, os, sys
from collections import Counter
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output")
OC, CO = "object_counting", "reasoning_about_colored_objects"
def sign_p(f, b):
    n = f + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(f, b) + 1)) / 2 ** n)
def load(arm):
    p = os.path.join(D, f"eval_{arm}.jsonl")
    return {r["uid"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else None
ok = lambda r: r["pal"] == r["gold"]
acc = lambda R, s: 100 * sum(ok(R[u]) for u in s) / max(1, len(s))
unm = lambda R, s: 100 * sum(R[u]["pal"] is None for u in s) / max(1, len(s))
cap = lambda R, s: 100 * sum(R[u]["ntok"] >= 510 for u in s) / max(1, len(s))
def cmp(A, B, sel, la, lb):
    fx = sum(ok(A[u]) and not ok(B[u]) for u in sel); br = sum(not ok(A[u]) and ok(B[u]) for u in sel)
    d = acc(A, sel) - acc(B, sel); p = sign_p(fx, br); valid = cap(A, sel) <= cap(B, sel) + 5
    print(f"  {la} {acc(A, sel):.1f} vs {lb} {acc(B, sel):.1f}: {d:+.1f} ({fx}/{br}, p={p:.3g}) | {la} unmatched {unm(A, sel):.1f}% "
          f"cap {cap(A, sel):.1f}% ({'valid' if valid else 'INVALID'}) | {lb} unmatched {unm(B, sel):.1f}% cap {cap(B, sel):.1f}%")
    return d, p, valid
V = load("VOTE") or {}
for r in V.values():
    c = Counter(x for x in r["pals"] if x); r["pal"] = c.most_common(1)[0][0] if c else None
    r["ntok"] = max(r["ntok"]) if r["ntok"] else 0
BP, BN = load("BASE_P0"), load("BASE_N")
GS = os.path.join(D, "gen_stats.json")
print("gen stats (train half):", open(GS).read().replace("\n", "") if os.path.exists(GS) else "-")
H = {}
for split in ("held", "train"):
    print(f"\n##### split={split}")
    for task, bname, B, arms, key in ((CO, "BASE_P0", BP, ("F1", "F2"), "H1"), (OC, "BASE_N", BN, ("N3", "N4"), "H2")):
        sel = [u for u, r in B.items() if r["task"] == task and r["split"] == split]
        print(f"{task} n={len(sel)}")
        res, h3 = [], []
        for k in arms:
            R = load(k)
            if not R: print(f"  {k} missing"); continue
            res.append(cmp(R, B, sel, k, bname))
            if split == "held" and V:
                d, p, v = cmp(R, V, sel, k, "VOTE"); h3.append(d >= 0)
        if split == "held":
            if V: cmp(V, B, sel, "VOTE", bname)
            H[key] = len(res) == 2 and all(d >= 8 and p < .05 and v for d, p, v in res)
            H["H3_" + task[:8]] = len(h3) == 2 and all(h3)
    if split == "held": print("  (BASE_N vs BASE_P0 on counting, reference)"); cmp(BN, BP, [u for u, r in BP.items() if r["task"] == OC and r["split"] == "held"], "BASE_N", "BASE_P0")
for k in ("F1", "F2", "N3", "N4"):
    tl = os.path.join(D, f"train_log_{k}.json")
    if os.path.exists(tl): L = json.load(open(tl)); print(k, "pairs", L.get("stats", {}).get("pairs"), "steps", L.get("steps"), "final margin", L.get("last", [0] * 4)[3])
print("\nVERDICTS (held-out):", {k: "PASS" if v else "FAIL" for k, v in H.items()})
