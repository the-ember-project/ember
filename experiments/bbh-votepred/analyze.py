"""Analyse bbh-votepred: python analyze.py [outdir]. Held-out greedy PAL (strict parser, as saved); seed means; sign tests; validity."""
import json, math, os, sys
from collections import Counter
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output")
TASKS = {"B": "boolean_expressions", "M": "multistep_arithmetic_two", "V": "navigate"}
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
    print(f"  {la} {acc(A, sel):.1f} vs {lb} {acc(B, sel):.1f}: {acc(A, sel) - acc(B, sel):+.1f} ({fx}/{br}, p={sign_p(fx, br):.3g}) | "
          f"{la} unmatched {unm(A, sel):.1f}% cap {cap(A, sel):.1f}% | {lb} unmatched {unm(B, sel):.1f}% cap {cap(B, sel):.1f}%")
V = load("VOTE") or {}
for r in V.values():
    c = Counter(x for x in r["pals"] if x); r["pal"] = c.most_common(1)[0][0] if c else None
    r["ntok"] = max(r["ntok"]) if r["ntok"] else 0
BP = load("BASE_P0")
GS = os.path.join(D, "gen_stats.json")
print("gen stats (train half):", open(GS).read().replace("\n", "") if os.path.exists(GS) else "-")
H, S = {}, {}
for ab, task in TASKS.items():
    sel = [u for u, r in BP.items() if r["task"] == task and r["split"] == "held"]
    print(f"\n## {task} held n={len(sel)}")
    if V: cmp(V, BP, sel, "VOTE", "BASE_P0")
    accs, valid_accs = [], []
    for k in (ab + "1", ab + "2"):
        R = load(k)
        if not R: print(f"  {k} missing"); continue
        cmp(R, BP, sel, k, "BASE_P0")
        if V: cmp(R, V, sel, k, "VOTE")
        a = acc(R, sel); accs.append(a)
        flag = unm(R, sel) > unm(BP, sel) + 10 or cap(R, sel) > cap(BP, sel) + 5
        if flag: print(f"  {k} FLAGGED (validity)")
        else: valid_accs.append(a)
        tl = os.path.join(D, f"train_log_{k}.json")
        if os.path.exists(tl):
            L = json.load(open(tl)); print(f"  {k} train stats {L.get('stats')} steps {L.get('steps')} final margin {L.get('last', [0]*4)[3]}")
    b, v = acc(BP, sel), (acc(V, sel) if V else float("nan"))
    for lab, A in (("all", accs), ("valid", valid_accs)):
        if len(A) < 2: print(f"  [{lab}] fewer than 2 arms; hypotheses not judged on this set"); continue
        m = sum(A) / len(A)
        print(f"  [{lab}] mean trained {m:.1f} | BASE {b:.1f} | VOTE {v:.1f} | trained−VOTE {m - v:+.1f} | trained−BASE {m - b:+.1f}")
        H[f"H1_{task[:8]}_{lab}"] = abs(m - v) <= 5
        if ab == "V": H[f"H2_navigate_{lab}"] = m <= b + 2
        if ab == "B": H[f"H3_boolean_{lab}"] = m >= b + 6
print("\nVERDICTS (held-out):", {k: "PASS" if x else "FAIL" for k, x in H.items()})
