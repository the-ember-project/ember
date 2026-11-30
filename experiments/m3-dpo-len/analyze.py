"""m3-dpo-len analysis: V, C, L1-L5 from per-question files (gpu-output/test_eval_<arm>.jsonl). Usage: analyze.py [dir]"""
import json, os, glob, sys
from math import comb
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output")

def bt(f, b):
    n = f + b
    if n == 0: return 1.0
    m = min(f, b); return min(1.0, 2 * sum(comb(n, i) for i in range(m + 1)) / 2 ** n)

def load(arm):
    p = os.path.join(D, f"test_eval_{arm}.jsonl")
    if not os.path.exists(p): return None
    return {r["idx"]: r for r in map(json.loads, open(p))}

A = {a: load(a) for a in ["BASE", "N1", "P1", "N2", "SOUPN", "NS"]}
A = {k: v for k, v in A.items() if v}
acc = {k: 100 * sum(r["correct"] for r in v.values()) / len(v) for k, v in A.items()}
hits = {k: sum(r["ntok"] >= 510 for r in v.values()) for k, v in A.items()}
mtok = {k: sum(r["ntok"] for r in v.values()) / len(v) for k, v in A.items()}
parsed = {k: 100 * sum(r["pred"] is not None for r in v.values()) / len(v) for k, v in A.items()}

def cmp(x, y):
    X, Y = A[x], A[y]; f = sum(X[i]["correct"] and not Y[i]["correct"] for i in X); b = sum(Y[i]["correct"] and not X[i]["correct"] for i in X)
    return 100 * (f - b) / len(X), f, b, bt(f, b)

logs, stats = {}, {}
for p in glob.glob(os.path.join(D, "train_log_*.json")): logs.update(json.load(open(p)))
for p in glob.glob(os.path.join(D, "train_stats_*.json")): stats[os.path.basename(p)[12:-5]] = json.load(open(p))
print("n =", len(A["BASE"]))
for k in A:
    lg = logs.get(k, {}); d = "" if k == "BASE" else "%+.2f (%d/%d, p=%.2g)" % cmp(k, "BASE")
    print(f"{k:6s} acc {acc[k]:.2f} parsed {parsed[k]:.1f} cap_hits {hits[k]:4d} mean_tok {mtok[k]:.0f} "
          f"steps {lg.get('steps','-')} E {stats.get(k,{}).get('E','-')} final_margin {lg.get('last',[None]*4)[3]}  {d}")
st = stats.get("N1") or stats.get("P1") or next(iter(stats.values()), {})
for arm in ("MIXR", "LEN"):
    s = st.get(arm, {})
    if s: print(f"pairs {arm}: " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in s.items()))
mean = lambda xs: sum(xs) / len(xs)
N = [a for a in ("N1", "N2") if a in A]
E = st.get("E", 0)
print(f"V: BASE 68-72 {68 <= acc['BASE'] <= 72} | parsed>=99 {all(v >= 99 for v in parsed.values())} | E>=3000 {E >= 3000} (E={E})")
if "P1" in A: print(f"C: P1 cap hits {hits['P1']} (>=100): {'yes' if hits['P1'] >= 100 else 'NO -> L3 uninformative'}")
if N:
    ok1 = len(N) == 2 and all(hits[a] <= 30 and mtok[a] <= 1.10 * mtok["BASE"] for a in N)
    print(f"L1 no drift: cap hits {[hits[a] for a in N]} (<=30), mean tok {[round(mtok[a]) for a in N]} (<= {1.1*mtok['BASE']:.0f}): {'PASS' if ok1 else 'FAIL'}")
    ds = [cmp(a, "BASE") for a in N]
    ok2 = len(N) == 2 and all(x[0] >= 2.0 and x[3] < .05 for x in ds)
    print(f"L2 each N-BASE >= +2, p<.05: {[('%+.2f' % x[0], round(x[3], 4)) for x in ds]}: {'PASS' if ok2 else 'FAIL'}")
    if "P1" in A:
        d3 = mean([acc[a] for a in N]) - acc["P1"]
        print(f"L3 mean(N)-P1 {d3:+.2f} (>= +2): {'PASS' if d3 >= 2 else 'FAIL'}")
        for a in N: print(f"   {a}-P1: %+.2f (%d/%d, p=%.2g)" % cmp(a, "P1"))
    d4 = mean([acc[a] for a in N]) - acc["BASE"]
    print(f"L4 mean(N)-BASE {d4:+.2f} (>= +4.5): {'PASS' if d4 >= 4.5 else 'FAIL'}")
    if "SOUPN" in A and len(N) == 2:
        best = max(N, key=lambda a: acc[a]); d = cmp("SOUPN", best)
        print(f"L5 SOUPN-best({best}) %+.2f (%d/%d, p=%.2g): {'PASS' if d[0] >= -0.5 else 'FAIL'}" % d)
    if "NS" in A: print("expl NS-mean(N) %+.2f; NS-BASE %+.2f (%d/%d, p=%.2g)" % ((acc["NS"] - mean([acc[a] for a in N]),) + cmp("NS", "BASE")))
