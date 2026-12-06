# Exploratory (#63): V10 under the L2 intended-answer scorer (CoT answers re-extracted with lenient2; PAL unchanged).
import gzip, json, os, sys, math
from collections import Counter
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scorer-audit"))
import lenient2
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output")
def r4(x):
    try:
        x = float(x); return round(x, 4) if math.isfinite(x) else None
    except Exception: return None
def vote(xs):
    xs = [r4(x) for x in xs]; xs = [x for x in xs if x is not None]
    return Counter(xs).most_common(1)[0][0] if xs else None
def ok(v, g): return v is not None and abs(v - float(g)) < 1e-6
def sp(f, b):
    n = f + b; k = min(f, b)
    return min(1, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1
picks = json.load(open(os.path.join(D, "picks.json")))
arms = {"S1p": picks["S1"]["pick"], "S2p": picks["S2"]["pick"], "BASE": "BASE"}
res = {}
for a, nm in arms.items():
    rows = {json.loads(l)["idx"]: json.loads(l) for l in gzip.open(os.path.join(D, f"test_mix_{nm}.jsonl.gz"), "rt")}
    g = {}
    for l in open(os.path.join(D, f"test_eval_{nm}.jsonl")):
        r = json.loads(l)
        if "idx" in r: g[r["idx"]] = r
    S, L = {}, {}
    for i, r in rows.items():
        S[i] = ok(vote([g[i]["pred"]] + r["cot"] + r["pal"][:5]), r["gold"])
        L[i] = ok(vote([lenient2.l2(g[i]["tail"])] + [lenient2.l2(t) for t in r["cot_tails"]] + r["pal"][:5]), r["gold"])
    res[a] = (S, L)
    print(f"{a} V10 strict {100*sum(S.values())/len(S):.2f}  L2 {100*sum(L.values())/len(L):.2f}")
for s in ("S1p", "S2p"):
    for j, lab in ((0, "strict"), (1, "L2")):
        A, B = res[s][j], res["BASE"][j]
        f = sum(A[i] and not B[i] for i in A); b = sum(B[i] and not A[i] for i in A)
        print(f"{lab} V10 {s}-BASE {100*(f-b)/len(A):+.2f} ({f}/{b}, p={sp(f,b):.3g})")
