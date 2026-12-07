"""Analyse bbh-paltransfer: python analyze.py [outdir]. Held-out greedy-PAL gains per arm (T, M1, M2) on tracking (3 tasks)
and OTHER (7 transfer tasks), fixes split by BASE failure type, per task, plus per-task label stats from gen_stats.json."""
import json, math, os, sys
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output")
TRACK = [f"tracking_shuffled_objects_{n}_objects" for n in ("three", "five", "seven")]
def sign_p(f, b):
    n = f + b
    if n == 0: return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(f, b) + 1)) / 2 ** n)
def load(arm):
    p = os.path.join(D, f"eval_{arm}.jsonl")
    return {r["uid"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else None
B = load("BASE"); ARMS = [(a, load(a)) for a in ("T", "M1", "M2")]; ARMS = [(a, R) for a, R in ARMS if R]
def acc(R, sel): return 100 * sum(R[u]["pal"] == R[u]["gold"] for u in sel) / max(1, len(sel))
GS = json.load(open(os.path.join(D, "gen_stats.json"))) if os.path.exists(os.path.join(D, "gen_stats.json")) else {}
for split in ("held", "train"):
    print(f"\n######## split {split} ({'confirmatory' if split == 'held' else 'exploratory'})")
    for fam, test in (("tracking", lambda t: t in TRACK), ("other", lambda t: t not in TRACK)):
        sel = [u for u, r in B.items() if r["split"] == split and test(r["task"])]
        unm = lambda R: 100 * sum(R[u]["pal"] is None for u in sel) / len(sel)
        cap = lambda R: 100 * sum(R[u]["ntok"] >= 510 for u in sel) / len(sel)
        print(f"=== {fam} n={len(sel)}: BASE PAL {acc(B, sel):.1f} unmatched {unm(B):.1f}% cap {cap(B):.1f}%")
        for arm, R in ARMS:
            fx = [u for u in sel if R[u]["pal"] == R[u]["gold"] and B[u]["pal"] != B[u]["gold"]]
            br = [u for u in sel if R[u]["pal"] != R[u]["gold"] and B[u]["pal"] == B[u]["gold"]]
            fw = sum(B[u]["pal"] is not None for u in fx)
            print(f"  {arm}: PAL {acc(R, sel):.1f} ({acc(R, sel) - acc(B, sel):+.2f}, {len(fx)}/{len(br)}, p={sign_p(len(fx), len(br)):.4g}) "
                  f"| fixes from matched-wrong BASE {fw}/{len(fx)} | unmatched {unm(R):.1f}% | cap {cap(R):.1f}% "
                  f"| tok/q {sum(R[u]['ntok'] for u in sel)/len(sel):.0f} vs {sum(B[u]['ntok'] for u in sel)/len(sel):.0f}")
    print("  per task: BASE / " + " / ".join(a for a, _ in ARMS) + "   [gen: label prec, coverage, greedy PAL on train half]")
    for t in sorted({r["task"] for r in B.values()}):
        s2 = [u for u in B if B[u]["split"] == split and B[u]["task"] == t]
        g = GS.get(t, {})
        print(f"   {t:42s} n={len(s2):3d} " + " / ".join(f"{acc(R, s2):.1f}" for R in [B] + [R for _, R in ARMS])
              + (f"   [{g.get('label_prec', 0):.2f}, {g.get('label_cov', 0):.2f}, {g.get('pal_greedy', 0):.2f}]" if g else ""))
for fn in ["gen_stats.json"] + [f"train_log_{a}.json" for a, _ in ARMS]:
    p = os.path.join(D, fn)
    if os.path.exists(p) and fn != "gen_stats.json": print(fn, open(p).read().replace("\n", "")[:700])
for f in ("tracking", "other"):
    if f in GS: print("gen", f, GS[f])
# H4: Spearman(label precision on train half, mean M1/M2 held-out gain) across tasks
try:
    Ms = [R for a, R in ARMS if a.startswith("M")]
    pts = []
    for t in sorted({r["task"] for r in B.values()}):
        s2 = [u for u in B if B[u]["split"] == "held" and B[u]["task"] == t]
        if t in GS and Ms: pts.append((GS[t]["label_prec"], sum(acc(R, s2) for R in Ms) / len(Ms) - acc(B, s2)))
    def rank(v): o = sorted(range(len(v)), key=lambda i: v[i]); r = [0] * len(v); [r.__setitem__(i, k) for k, i in enumerate(o)]; return r
    if len(pts) >= 3:
        x, y = rank([p[0] for p in pts]), rank([p[1] for p in pts]); n = len(pts)
        print(f"H4 Spearman(label prec, mean M gain) over {n} tasks: {1 - 6 * sum((a - b) ** 2 for a, b in zip(x, y)) / (n * (n * n - 1)):.2f} (ties broken by order)")
except Exception as e: print("H4 failed:", e)
