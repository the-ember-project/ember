"""Analyse bbh-paltrain: python analyze.py [outdir]. Per seed: held-out greedy-PAL gain, fixes split by BASE failure type, per task."""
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
def acc(R, sel): return 100 * sum(R[u]["pal"] == R[u]["gold"] for u in sel) / max(1, len(sel))
for split in ("held", "train"):
    sel = [u for u, r in B.items() if r["split"] == split]
    unm = lambda R: 100 * sum(R[u]["pal"] is None for u in sel) / len(sel)
    cap = lambda R: 100 * sum(R[u]["ntok"] >= 510 for u in sel) / len(sel)
    print(f"\n=== split {split} ({'confirmatory' if split == 'held' else 'exploratory'}) n={len(sel)} ===")
    print(f"BASE PAL {acc(B, sel):.1f} unmatched {unm(B):.1f}% cap {cap(B):.1f}%")
    for arm in ("S1", "S2"):
        R = load(arm)
        if R is None: continue
        fx = [u for u in sel if R[u]["pal"] == R[u]["gold"] and B[u]["pal"] != B[u]["gold"]]
        br = [u for u in sel if R[u]["pal"] != R[u]["gold"] and B[u]["pal"] == B[u]["gold"]]
        fx_wrong = sum(B[u]["pal"] is not None for u in fx)
        print(f"  {arm}: PAL {acc(R, sel):.1f} ({acc(R, sel) - acc(B, sel):+.2f}, {len(fx)}/{len(br)}, p={sign_p(len(fx), len(br)):.4f}) "
              f"| fixes from matched-wrong BASE {fx_wrong}/{len(fx)} | unmatched {unm(R):.1f}% | cap {cap(R):.1f}% "
              f"| tok/q {sum(R[u]['ntok'] for u in sel)/len(sel):.0f} vs {sum(B[u]['ntok'] for u in sel)/len(sel):.0f}")
    print("  per task: BASE / S1 / S2")
    for t in sorted({r["task"] for r in B.values()}):
        s2 = [u for u in sel if B[u]["task"] == t]
        print(f"   {t:42s} " + " / ".join(f"{acc(R, s2):.1f}" for R in [B] + [x for x in (load('S1'), load('S2')) if x]))
for fn in ("gen_stats.json", "train_log_S1.json", "train_log_S2.json"):
    p = os.path.join(D, fn)
    if os.path.exists(p): print(fn, open(p).read().replace("\n", "")[:600])
