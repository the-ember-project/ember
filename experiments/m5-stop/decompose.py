"""Exploratory (#62): where does the training gain under voting come from? Cross-arm votes on m5-stop's saved test mix rows.
Votes use the same order/tie rule as run.py: mix7 = cot[:2] + pal[:5], plurality, ties -> earliest."""
import json, gzip, math, sys
from collections import Counter
import os; D = os.environ.get("MIXDIR", "experiments/m5-stop/gpu-output/")
def load(a): return {r["idx"]: r for r in map(json.loads, gzip.open(D + f"test_mix_{a}.jsonl.gz", "rt"))}
def same(a, b):
    try: return a is not None and b is not None and abs(float(a) - float(b)) < 1e-4
    except Exception: return False
def vote(xs):
    xs = [x for x in xs if x is not None and isinstance(x, (int, float)) and math.isfinite(x)]
    if not xs: return None
    c = Counter(round(x, 4) for x in xs); best = max(c.values())
    for x in xs:
        if c[round(x, 4)] == best: return x
def sign_p(f, b):
    n = f + b; k = min(f, b)
    if n == 0: return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
B = load("BASE"); arms = {a: load(a) for a in os.environ.get("ARMS", "S1_s40,S2_s40,SOUP").split(",")}
idx = sorted(B)
def acc(fn): return [same(fn(i), B[i]["gold"]) for i in idx]
def rep(name, ok, ref=None):
    s = f"{name:34s} {100*sum(ok)/len(ok):6.2f}"
    if ref is not None:
        f = sum(a and not r for a, r in zip(ok, ref)); b = sum(r and not a for a, r in zip(ok, ref))
        s += f"  vs BASE-same-config: +{f}/-{b} d={100*(f-b)/len(ok):+.2f} p={sign_p(f,b):.3g}"
    print(s)
cfg = {
 "mix7 (2cot+5pal)": lambda R, Q: (lambda i: vote(R[i]["cot"][:2] + Q[i]["pal"][:5])),
 "cot-only vote (greedy+4cot)": lambda R, Q: (lambda i: vote([R[i]["greedy"]] + R[i]["cot"][:4])),
 "pal-only vote (5pal)": lambda R, Q: (lambda i: vote(Q[i]["pal"][:5])),
 "greedy": lambda R, Q: (lambda i: R[i]["greedy"]),
}
print("n =", len(idx))
for k, mk in cfg.items():
    base = acc(mk(B, B)); rep(f"BASE  {k}", base)
    for a, A in arms.items():
        rep(f"{a:5s} {k}", acc(mk(A, A)), base)
for a, A in arms.items():
    base = acc(cfg["mix7 (2cot+5pal)"](B, B))
    rep(f"mix7 {a}-CoT + BASE-PAL", acc(cfg["mix7 (2cot+5pal)"](A, B)), base)
    rep(f"mix7 BASE-CoT + {a}-PAL", acc(cfg["mix7 (2cot+5pal)"](B, A)), base)
# PAL agreement: how often PAL-majority decides mix7
for a, A in [("BASE", B)] + list(arms.items()):
    pv = [vote(A[i]["pal"][:5]) for i in idx]; m = [vote(A[i]["cot"][:2] + A[i]["pal"][:5]) for i in idx]
    print(f"{a}: mix7 == pal-vote on {100*sum(same(x,y) for x,y in zip(pv,m))/len(idx):.1f}%; pal no-answer (all 5 None) {100*sum(all(p is None for p in A[i]['pal'][:5]) for i in idx)/len(idx):.1f}%")
