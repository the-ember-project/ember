"""bbh-iter3 analysis: held-out greedy/vote per round, pooled + per-chain sign tests, H1-H3 verdicts (README ## Prediction)."""
import json, os, sys, glob
from math import comb
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), sys.argv[1] if len(sys.argv) > 1 else "gpu-output")
def sp(f, b):
    n = f + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(f, b) + 1)) / 2 ** n)
def L(arm):
    p = os.path.join(D, f"eval_{arm}.jsonl")
    if not os.path.exists(p): return None
    return {r["uid"]: r for r in map(json.loads, open(p)) if r["split"] == "held"}
def acc(R): return 100 * sum(r["pal"] == r["gold"] for r in R.values()) / len(R)
def disc(A, B):
    return (sum(A[u]["pal"] == A[u]["gold"] and B[u]["pal"] != B[u]["gold"] for u in A),
            sum(B[u]["pal"] == B[u]["gold"] and A[u]["pal"] != A[u]["gold"] for u in A))
def info(R): return f"unm {100*sum(r['pal'] is None for r in R.values())/len(R):.1f}% cap {100*sum(r.get('ntok',0)>=510 for r in R.values())/len(R):.1f}%"
for f in sorted(glob.glob(os.path.join(D, "gen*_stats.json"))): print(os.path.basename(f), json.load(open(f)))
B, V0 = L("BASE_N"), L("VOTE0")
for n, R in (("BASE_N", B), ("VOTE0", V0)):
    if R: print(f"{n} {acc(R):.1f} n={len(R)} {info(R)}")
C = ["C1", "C2", "C3", "C4"]; diffs = {"21": [], "32": [], "1B": []}; pool = {"21": [0, 0], "32": [0, 0], "1B": [0, 0]}; vt = []
for c in C:
    A = {k: L(f"{c}{k}") for k in ("R1", "R2", "R3", "VOTE1", "VOTE2")}
    tl = {}
    for k in ("R1", "R2", "R3"):
        p = os.path.join(D, f"train_log_{c}{k}.json")
        if os.path.exists(p): t = json.load(open(p)); tl[k] = (t["stats"].get("pairs"), t["steps"], t["last"][3])
    print(f"\n{c}: train (pairs, steps, final margin) {tl}")
    print("  " + "  ".join(f"{k} {acc(R):.1f} ({info(R)})" for k, R in A.items() if R))
    for key, (x, y) in {"21": ("R2", "R1"), "32": ("R3", "R2"), "1B": ("R1", None)}.items():
        X, Y = A[x], (A[y] if y else B)
        if X and Y:
            f, b = disc(X, Y); diffs[key].append(acc(X) - acc(Y)); pool[key][0] += f; pool[key][1] += b
            print(f"  {x} vs {y or 'BASE_N'}: {acc(X)-acc(Y):+.1f} ({f}/{b}, p={sp(f,b):.3g})")
    for x, y in (("R2", "VOTE1"), ("R3", "VOTE2")):
        if A[x] and A[y]: vt.append(abs(acc(A[x]) - acc(A[y]))); print(f"  |{x} - {y}| = {vt[-1]:.1f}")
print()
for key, nm in (("1B", "R1-BASE_N"), ("21", "R2-R1"), ("32", "R3-R2")):
    if diffs[key]:
        m = sum(diffs[key]) / len(diffs[key]); f, b = pool[key]
        print(f"{nm}: per-chain {[round(d,1) for d in diffs[key]]} mean {m:+.2f} pooled {f}/{b} p={sp(f,b):.3g}")
V = {}
def verdict(key):
    if len(diffs[key]) < 4: return f"INCOMPLETE ({len(diffs[key])} chains)"
    m = sum(diffs[key]) / 4; f, b = pool[key]
    return ("PASS" if m >= 1 and sp(f, b) < .05 else "FAIL") + f" (mean {m:+.2f}, pooled {f}/{b} p={sp(f,b):.3g})"
V["H1 R2>R1"] = verdict("21"); V["H2 R3>R2"] = verdict("32")
V["H3 |Rk-VOTE(k-1)|<=5"] = (("PASS" if sum(vt) / len(vt) <= 5 else "FAIL") + f" (mean {sum(vt)/len(vt):.2f} over {len(vt)})") if vt else "INCOMPLETE"
print("VERDICTS:", json.dumps(V, indent=1))
