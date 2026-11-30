"""m3-dpo-sampo analysis: V, Q1-Q5, C from gpu-output/test_eval_<arm>.jsonl. Usage: analyze.py [gpu-output dir]"""
import json, os, glob, sys
from math import comb
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output")
def bt(f, b):
    n = f + b
    if n == 0: return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(f, b) + 1)) / 2 ** n)
A = {}
for arm in ["BASE", "S1", "S2", "SOUPS", "LM1", "P1"]:
    p = os.path.join(D, f"test_eval_{arm}.jsonl")
    if os.path.exists(p): A[arm] = {r["idx"]: r for r in map(json.loads, open(p))}
logs = {}
for p in glob.glob(os.path.join(D, "train_log_*.json")): logs.update(json.load(open(p)))
st = json.load(open(os.path.join(D, "train_stats.json"))) if os.path.exists(os.path.join(D, "train_stats.json")) else {}
acc = {k: 100 * sum(r["correct"] for r in v.values()) / len(v) for k, v in A.items()}
hits = {k: sum(r["ntok"] >= 510 for r in v.values()) for k, v in A.items()}
mtok = {k: sum(r["ntok"] for r in v.values()) / len(v) for k, v in A.items()}
parsed = {k: 100 * sum(r["pred"] is not None for r in v.values()) / len(v) for k, v in A.items()}
def cmp(x, y):
    X, Y = A[x], A[y]; f = sum(X[i]["correct"] and not Y[i]["correct"] for i in X); b = sum(Y[i]["correct"] and not X[i]["correct"] for i in X)
    return 100 * (f - b) / len(X), f, b, bt(f, b)
print("n =", len(A["BASE"]))
for k in A:
    lg = logs.get(k, {}); d = "" if k == "BASE" else "%+.2f (%d/%d, p=%.2g)" % cmp(k, "BASE")
    print(f"{k:6s} acc {acc[k]:.2f} parsed {parsed[k]:.1f} cap_hits {hits[k]:4d} mean_tok {mtok[k]:.0f} steps {lg.get('steps','-')} "
          f"n {lg.get('n','-')} final_margin {lg.get('last',[None]*4)[3]}  {d}")
for arm in ("MIXR", "LM"):
    if arm in st: print(f"pairs {arm}: " + ", ".join(f"{a}={v:.3f}" if isinstance(v, float) else f"{a}={v}" for a, v in st[arm].items()))
S = [a for a in ("S1", "S2") if a in A]
print(f"V: BASE 68-72 {68 <= acc['BASE'] <= 72} | parsed>=99 {all(v >= 99 for v in parsed.values())} | S n>=4000 {all(logs.get(a, {}).get('n', 0) >= 4000 for a in S)}")
if S:
    ok = len(S) == 2 and all(hits[a] <= 60 and mtok[a] <= 1.15 * mtok["BASE"] for a in S)
    print(f"Q1 no collapse: cap hits {[hits[a] for a in S]} (<=60), mean tok {[round(mtok[a]) for a in S]} (<= {1.15*mtok['BASE']:.0f}): {'PASS' if ok else 'FAIL'}")
    ds = [cmp(a, "BASE") for a in S]
    print(f"Q2 each S-BASE >= +2, p<.05: {[('%+.2f' % x[0], round(x[3], 4)) for x in ds]}: {'PASS' if len(S) == 2 and all(x[0] >= 2 and x[3] < .05 for x in ds) else 'FAIL'}")
    if "P1" in A:
        m = sum(acc[a] for a in S) / len(S) - acc["P1"]
        print(f"Q3 mean(S)-P1 {m:+.2f} (>= +3): {'PASS' if m >= 3 else 'FAIL'}; " + "; ".join(f"{a}-P1 %+.2f (%d/%d, p=%.2g)" % cmp(a, "P1") for a in S))
    else:
        print(f"Q3 (expl., P1 skipped) mean(S) vs historical P1 58.07: {sum(acc[a] for a in S)/len(S) - 58.07:+.2f}")
    if "SOUPS" in A:
        b = max(S, key=lambda a: acc[a]); d = cmp("SOUPS", b)
        print(f"Q5 SOUPS-best({b}) %+.2f (%d/%d, p=%.2g): {'PASS' if d[0] >= -0.5 else 'FAIL'}" % d)
if "P1" in A: print(f"C P1 cap hits {hits['P1']} (>=100): {'yes' if hits['P1'] >= 100 else 'no'}")
if "LM1" in A:
    d = cmp("LM1", "BASE"); print(f"Q4 LM1 cap hits {hits['LM1']}, LM1-BASE %+.2f (%d/%d, p=%.2g): {'PASS' if hits['LM1'] <= 60 and d[0] >= 2 and d[3] < .05 else 'FAIL'}" % d)
