"""bbh-diverse analysis: H1 train-half diversity, H2 held-out vote headroom, H3 R2h vs R2a (README ## Prediction)."""
import json, os, sys, glob, gzip
from math import comb
from collections import Counter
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
def info(R): return f"noexec {100*sum(r['pal'] is None for r in R.values())/len(R):.1f}% cap {100*sum(r.get('ntok',0)>=510 for r in R.values())/len(R):.1f}%"
def genstats(tag):
    p = os.path.join(D, f"{tag}_answers.jsonl.gz")
    if not os.path.exists(p): return None
    R = [json.loads(l) for l in gzip.open(p, "rt")]; n = len(R); S = [r["pal"][1:] for r in R]
    vote = sum((Counter(x for x in s if x).most_common(1) or [(None, 0)])[0][0] == r["gold"] for s, r in zip(S, R)) / n
    return dict(n=n, greedy=sum(r["pal"][0] == r["gold"] for r in R) / n, vote=vote,
                pass11=sum(r["gold"] in s for s, r in zip(S, R)) / n, distinct=sum(len(set(s)) for s in S) / n,
                unanimous=sum(len(set(s)) == 1 for s in S) / n, noexec=sum(x is None for s in S for x in s) / max(1, sum(map(len, S))))
g0 = genstats("gen0"); print("gen0 (BASE, T=0.8)", {k: round(v, 3) for k, v in g0.items()} if g0 else None)
B, V0 = L("BASE_N"), L("VOTE0")
for n, R in (("BASE_N", B), ("VOTE0", V0)):
    if R: print(f"{n} {acc(R):.1f} n={len(R)} {info(R)}")
C = ["C1", "C2", "C3", "C4"]
H1d, H1p, H2, D3, P3, D2a, D2h = [], [], [], [], [0, 0], [], []
for c in C:
    print(f"\n{c}:")
    ga, gh = genstats(f"gen_{c}R1a"), genstats(f"gen_{c}R1h")
    for nm, g in (("T0.8", ga), ("T1.2", gh)):
        if g: print(f"  train-half R1 samples {nm}: " + " ".join(f"{k} {v:.3f}" for k, v in g.items() if k != "n"))
    if ga and gh: H1d.append(gh["distinct"] / ga["distinct"]); H1p.append(100 * (gh["pass11"] - ga["pass11"]))
    for k in ("R2a", "R2h"):
        p = os.path.join(D, f"train_log_{c}{k}.json")
        if os.path.exists(p):
            t = json.load(open(p)); st = t["stats"]; q = st.get("object_counting_q", 0)
            print(f"  train {k}: pairs {st.get('pairs')} steps {t['steps']} final margin {t['last'][3]:.2f} "
                  f"pair-label prec {st.get('object_counting_q_label_correct', 0)}/{q}")
    A = {k: L(f"{c}{k}") for k in ("R1", "R2a", "R2h", "VOTE1a", "VOTE1h")}
    print("  " + "  ".join(f"{k} {acc(R):.1f} ({info(R)})" for k, R in A.items() if R))
    if A["R1"] and A["VOTE1a"] and A["VOTE1h"]:
        H2.append((acc(A["VOTE1h"]) - acc(A["R1"])) - (acc(A["VOTE1a"]) - acc(A["R1"])))
        print(f"  VOTE1a-R1 {acc(A['VOTE1a'])-acc(A['R1']):+.1f}  VOTE1h-R1 {acc(A['VOTE1h'])-acc(A['R1']):+.1f}")
    for x, y, lst in (("R2a", "R1", D2a), ("R2h", "R1", D2h), ("R2h", "R2a", D3)):
        if A[x] and A[y]:
            f, b = disc(A[x], A[y]); lst.append(acc(A[x]) - acc(A[y]))
            if lst is D3: P3[0] += f; P3[1] += b
            print(f"  {x} vs {y}: {acc(A[x])-acc(A[y]):+.1f} ({f}/{b}, p={sp(f,b):.3g})")
    if A["R1"] and B:
        f, b = disc(A["R1"], B); print(f"  R1 vs BASE_N: {acc(A['R1'])-acc(B):+.1f} ({f}/{b}, p={sp(f,b):.3g})")
m = lambda xs: sum(xs) / len(xs) if xs else float("nan")
print(f"\nR2a-R1 per chain {[round(d,1) for d in D2a]} mean {m(D2a):+.2f}; R2h-R1 {[round(d,1) for d in D2h]} mean {m(D2h):+.2f}")
print(f"R2h-R2a per chain {[round(d,1) for d in D3]} mean {m(D3):+.2f} pooled {P3[0]}/{P3[1]} p={sp(*P3):.3g}")
V = {}
V["H1 diversity"] = ("INCOMPLETE" if len(H1d) < 4 else ("PASS" if m(H1d) >= 1.5 and m(H1p) >= 5 else "FAIL")) + \
    f" (distinct ratio {m(H1d):.2f}, pass@11 diff {m(H1p):+.1f}, n={len(H1d)})"
V["H2 vote headroom"] = ("INCOMPLETE" if len(H2) < 4 else ("PASS" if m(H2) >= 2 else "FAIL")) + f" (mean {m(H2):+.2f}, n={len(H2)})"
V["H3 R2h>R2a"] = ("INCOMPLETE" if len(D3) < 4 else ("PASS" if m(D3) >= 1 and sp(*P3) < .05 else "FAIL")) + \
    f" (mean {m(D3):+.2f}, pooled {P3[0]}/{P3[1]} p={sp(*P3):.3g})"
print("VERDICTS:", json.dumps(V, indent=1))
