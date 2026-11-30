"""m3-dpo-sampo2 analysis: V, K1-K3 from gpu-output/{A,B}/test_eval_<arm>.jsonl. Usage: analyze.py [gpu-output dir]"""
import json, os, glob, sys
from math import comb
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output")
def bt(f, b):
    n = f + b
    if n == 0: return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(f, b) + 1)) / 2 ** n)
A, logs = {}, {}
PIPES = (("A", ["BASE", "P2", "SP2"]), ("B", ["BASE", "P3", "SP3"]))
for pipe, arms in PIPES:
    d = os.path.join(D, pipe)
    for arm in arms:
        p = os.path.join(d, f"test_eval_{arm}.jsonl")
        if os.path.exists(p): A[arm if arm != "BASE" else "BASE_" + pipe] = {r["idx"]: r for r in map(json.loads, open(p))}
    for p in glob.glob(os.path.join(d, "train_log_*.json")): logs.update(json.load(open(p)))
own = {"P2": "BASE_A", "SP2": "BASE_A", "P3": "BASE_B", "SP3": "BASE_B"}
acc = {k: 100 * sum(r["correct"] for r in v.values()) / len(v) for k, v in A.items()}
hits = {k: sum(r["ntok"] >= 510 for r in v.values()) for k, v in A.items()}
mtok = {k: sum(r["ntok"] for r in v.values()) / len(v) for k, v in A.items()}
parsed = {k: 100 * sum(r["pred"] is not None for r in v.values()) / len(v) for k, v in A.items()}
def cmp(x, y):
    X, Y = A[x], A[y]; f = sum(X[i]["correct"] and not Y[i]["correct"] for i in X); b = sum(Y[i]["correct"] and not X[i]["correct"] for i in X)
    return 100 * (f - b) / len(X), f, b, bt(f, b)
for k in A:
    lg = logs.get(k, {}); d = "" if k.startswith("BASE") else "%+.2f (%d/%d, p=%.2g) vs %s" % (cmp(k, own[k]) + (own[k],))
    print(f"{k:6s} acc {acc[k]:.2f} parsed {parsed[k]:.1f} cap_hits {hits[k]:4d} mean_tok {mtok[k]:.0f} steps {lg.get('steps','-')} "
          f"n {lg.get('n','-')} final_margin {lg.get('last',[None]*4)[3]}  {d}")
print("V: BASE 68-72", all(68 <= acc[b] <= 72 for b in A if b.startswith("BASE")), "| parsed>=99", all(v >= 99 for v in parsed.values()),
      "| n>=1200", len(logs) == 4 and all(lg.get("n", 0) >= 1200 for lg in logs.values()))
pairs = [(p, s) for p, s in (("P2", "SP2"), ("P3", "SP3")) if p in A and s in A]
if pairs:
    ds = [cmp(s, p) for p, s in pairs]
    for (p, s), d in zip(pairs, ds): print(f"  {s}-{p} %+.2f (%d/%d, p=%.2g)" % d)
    m = sum(d[0] for d in ds) / len(ds)
    print(f"K1 mean(SP-P) {m:+.2f} (>= +1, none < 0): {'PASS' if len(ds) == 2 and m >= 1 and all(d[0] >= 0 for d in ds) else 'FAIL'}")
    g = [cmp(s, own[s]) for _, s in pairs]
    print(f"K2 SP-BASE {[('%+.2f' % x[0], round(x[3], 4)) for x in g]} (each >= +2, p<.05): {'PASS' if len(g) == 2 and all(x[0] >= 2 and x[3] < .05 for x in g) else 'FAIL'}")
    hs, hp = sum(hits[s] for _, s in pairs), sum(hits[p] for p, _ in pairs)
    print(f"K3 SP cap hits {hs} <= P cap hits {hp}: {'PASS' if hs <= hp else 'FAIL'}")
