"""m3-dpo-len2 analysis: V, K1-K4 from gpu-output/{A,B}/test_eval_<arm>.jsonl. Usage: analyze.py [gpu-output dir]"""
import json, os, glob, sys
from math import comb
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output")

def bt(f, b):
    n = f + b
    if n == 0: return 1.0
    m = min(f, b); return min(1.0, 2 * sum(comb(n, i) for i in range(m + 1)) / 2 ** n)

A, logs, stats = {}, {}, {}
for pipe, arms in (("A", ["BASE", "N1", "P1"]), ("B", ["BASE", "N2", "SP1"])):
    d = os.path.join(D, pipe)
    for arm in arms:
        p = os.path.join(d, f"test_eval_{arm}.jsonl")
        if os.path.exists(p): A[arm if arm != "BASE" else "BASE_" + pipe] = {r["idx"]: r for r in map(json.loads, open(p))}
    for p in glob.glob(os.path.join(d, "train_log_*.json")): logs.update(json.load(open(p)))
    for p in glob.glob(os.path.join(d, "train_stats_*.json")): stats[os.path.basename(p)[12:-5]] = json.load(open(p))
own = {"N1": "BASE_A", "P1": "BASE_A", "N2": "BASE_B", "SP1": "BASE_B"}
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
          f"E {stats.get(k,{}).get('E','-')} final_margin {lg.get('last',[None]*4)[3]}  {d}")
for k, s in stats.items():
    for arm in ("MIXR", "LEN"):
        if arm in s: print(f"pairs {k}/{arm}: " + ", ".join(f"{a}={v:.3f}" if isinstance(v, float) else f"{a}={v}" for a, v in s[arm].items()))
bases = [k for k in A if k.startswith("BASE")]
print("V: BASE 68-72", all(68 <= acc[b] <= 72 for b in bases), "| parsed>=99", all(v >= 99 for v in parsed.values()),
      "| E>=1200", all(s.get("E", 0) >= 1200 for s in stats.values()), {k: s.get("E") for k, s in stats.items()})
N = [a for a in ("N1", "N2") if a in A]
if N:
    print(f"K1 N cap hits {[hits[a] for a in N]} (each <=30): {'PASS' if len(N) == 2 and all(hits[a] <= 30 for a in N) else 'FAIL'}")
    ds = [cmp(a, own[a]) for a in N]; m = sum(x[0] for x in ds) / len(ds)
    print(f"K2 mean(N-BASE) {m:+.2f}, p {[round(x[3], 4) for x in ds]} (>=+3, each p<.05): {'PASS' if len(N) == 2 and m >= 3 and all(x[3] < .05 for x in ds) else 'FAIL'}")
if "N1" in A and "P1" in A: print("K3 N1-P1 %+.2f (%d/%d, p=%.2g) (>= +1): " % cmp("N1", "P1") + ("PASS" if cmp("N1", "P1")[0] >= 1 else "FAIL"))
if "SP1" in A:
    d = cmp("SP1", "BASE_B"); ok = hits["SP1"] <= 30 and d[0] >= 2 and d[3] < .05
    print(f"K4 SP1 cap hits {hits['SP1']}, SP1-BASE_B %+.2f (%d/%d, p=%.2g): {'PASS' if ok else 'FAIL'}" % d)
    if "N2" in A: print("expl N2-SP1 %+.2f (%d/%d, p=%.2g)" % cmp("N2", "SP1"))
