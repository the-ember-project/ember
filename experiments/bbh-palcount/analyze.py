"""Analyse bbh-palcount: python analyze.py [outdir]. Held-out greedy PAL; exact sign tests; validity (cap hits)."""
import json, math, os, sys
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output")
OC, CO = "object_counting", "reasoning_about_colored_objects"
def sign_p(f, b):
    n = f + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(f, b) + 1)) / 2 ** n)
def load(arm):
    p = os.path.join(D, f"eval_{arm}.jsonl")
    return {r["uid"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else None
acc = lambda R, s: 100 * sum(R[u]["pal"] == R[u]["gold"] for u in s) / max(1, len(s))
unm = lambda R, s: 100 * sum(R[u]["pal"] is None for u in s) / max(1, len(s))
cap = lambda R, s: 100 * sum(R[u]["ntok"] >= 510 for u in s) / max(1, len(s))
def cmp(A, B, sel, la, lb, thr):
    fx = sum(A[u]["pal"] == A[u]["gold"] and B[u]["pal"] != B[u]["gold"] for u in sel)
    br = sum(A[u]["pal"] != A[u]["gold"] and B[u]["pal"] == B[u]["gold"] for u in sel)
    d = acc(A, sel) - acc(B, sel); p = sign_p(fx, br); valid = cap(A, sel) <= cap(B, sel) + 5
    print(f"  {la} {acc(A, sel):.1f} vs {lb} {acc(B, sel):.1f}: {d:+.1f} ({fx}/{br}, p={p:.3g}) | {la} unmatched {unm(A, sel):.1f}% cap {cap(A, sel):.1f}% "
          f"({'valid' if valid else 'INVALID'}) | {lb} unmatched {unm(B, sel):.1f}% cap {cap(B, sel):.1f}%")
    return d, p, valid
BP, BN = load("BASE_P0"), load("BASE_N")
GS = json.load(open(os.path.join(D, "gen_stats.json"))) if os.path.exists(os.path.join(D, "gen_stats.json")) else {}
print("gen stats (train half, label-free labels):", json.dumps(GS))
for split in ("held", "train"):
    print(f"\n##### split={split}")
    so = [u for u, r in BP.items() if r["task"] == OC and r["split"] == split]
    sc = [u for u, r in BP.items() if r["task"] == CO and r["split"] == split]
    print(f"object_counting n={len(so)}  (palnew reference, held: BASE(P0) 29.6, O1 75.2, O2 74.4)")
    d2, p2, _ = cmp(BN, BP, so, "BASE_N", "BASE_P0", 22.6)
    h1 = []
    for k in (1, 2):
        R = load(f"N{k}")
        if R: h1.append(cmp(R, BN, so, f"N{k}", "BASE_N", 8)); cmp(R, BP, so, f"N{k}", "BASE_P0", 0)
        else: print(f"  N{k} missing")
    print(f"colored_objects n={len(sc)}")
    h3 = []
    for k in (1, 2):
        R = load(f"C{k}")
        if R: h3.append(cmp(R, BP, sc, f"C{k}", "BASE_P0", 8))
        else: print(f"  C{k} missing")
    cmp(BN, BP, sc, "BASE_N", "BASE_P0", 0)
    if split == "held":
        H = dict(H1=len(h1) == 2 and all(d >= 8 and p < .05 and v for d, p, v in h1), H2=d2 >= 22.6,
                 H3=len(h3) == 2 and all(d >= 8 and p < .05 and v for d, p, v in h3))
for k in ("N1", "N2", "C1", "C2"):
    tl = os.path.join(D, f"train_log_{k}.json")
    if os.path.exists(tl): L = json.load(open(tl)); print(k, "pairs", L.get("stats", {}).get("pairs"), "steps", L.get("steps"), "final margin", L.get("last", [0] * 4)[3])
print("\nVERDICTS (held-out):", {k: "PASS" if v else "FAIL" for k, v in H.items()})
