"""m3-dpo-reg analysis: R1-R5 from per-question files (gpu-output/test_eval_<arm>.jsonl)."""
import json, os, glob
from math import comb
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output")

def bt(f, b):
    n = f + b
    if n == 0: return 1.0
    m = min(f, b); return min(1.0, 2 * sum(comb(n, i) for i in range(m + 1)) / 2 ** n)

def load(arm):
    p = os.path.join(D, f"test_eval_{arm}.jsonl")
    if not os.path.exists(p): return None
    return {r["idx"]: r for r in map(json.loads, open(p))}

A = {a: load(a) for a in ["BASE", "S1", "S2", "M1", "M2", "R1", "R2", "SOUPS", "SOUPM", "SOUPR"]}
A = {k: v for k, v in A.items() if v}
acc = {k: 100 * sum(r["correct"] for r in v.values()) / len(v) for k, v in A.items()}
hits = {k: sum(r["ntok"] >= 510 for r in v.values()) for k, v in A.items()}
parsed = {k: 100 * sum(r["pred"] is not None for r in v.values()) / len(v) for k, v in A.items()}

def cmp(x, y):
    X, Y = A[x], A[y]; f = sum(X[i]["correct"] and not Y[i]["correct"] for i in X); b = sum(Y[i]["correct"] and not X[i]["correct"] for i in X)
    return 100 * (f - b) / len(X), f, b, bt(f, b)

logs = {}
for p in glob.glob(os.path.join(D, "train_log_*.json")): logs.update(json.load(open(p)))
stats = {}
for p in glob.glob(os.path.join(D, "train_stats_*.json")): stats[os.path.basename(p)[12:-5]] = json.load(open(p))
print("n =", len(A["BASE"]))
for k in A:
    lg = logs.get(k, {}); d = "" if k == "BASE" else "%+.2f (%d/%d, p=%.2g)" % cmp(k, "BASE")
    print(f"{k:6s} acc {acc[k]:.2f} parsed {parsed[k]:.1f} cap_hits {hits[k]:4d} mean_tok {sum(r['ntok'] for r in A[k].values())/len(A[k]):.0f} "
          f"steps {lg.get('steps','-')} E {stats.get(k,{}).get('E','-')} final_margin {lg.get('last',[None]*4)[3]}  {d}")
mean = lambda xs: sum(xs) / len(xs)
fam = lambda f: [a for a in (f + "1", f + "2") if a in A]
S, M, R = fam("S"), fam("M"), fam("R")
print("validity BASE 68-72:", 68 <= acc["BASE"] <= 72, "| parsed>=99:", all(v >= 99 for v in parsed.values()))
if S and R:
    d = mean([acc[a] for a in R]) - mean([acc[a] for a in S]); ok = d >= 1.0 and all(acc[a] > mean([acc[s] for s in S]) for a in R)
    print(f"R1 mean(R)-mean(S) {d:+.2f} (R seeds {[round(acc[a],2) for a in R]}; >= +1 and each R > mean S): {'PASS' if ok else 'FAIL'}")
    for a, s in zip(R, S): print(f"   {a}-{s}: %+.2f (%d/%d, p=%.2g)" % cmp(a, s))
if S and M:
    d = mean([acc[a] for a in M]) - mean([acc[a] for a in S])
    print(f"R2 mean(M)-mean(S) {d:+.2f} (>= +1): {'PASS' if d >= 1 else 'FAIL'}")
    for a, s in zip(M, S): print(f"   {a}-{s}: %+.2f (%d/%d, p=%.2g)" % cmp(a, s))
ok3 = all(hits[a] <= 65 and acc[a] > acc["BASE"] for a in M + R)
print(f"R3 no collapse in {M+R} (cap hits <= 65, > BASE): {'PASS' if ok3 else 'FAIL'}")
if S:
    ds = [cmp(a, "BASE") for a in S]
    ok4 = mean([x[0] for x in ds]) >= 2.0 and all(x[3] < .05 for x in ds)
    print(f"R4 mean(S)-BASE {mean([x[0] for x in ds]):+.2f}, p {[round(x[3],4) for x in ds]}: {'PASS' if ok4 else 'FAIL'}")
n5 = 0
for f, ing in (("SOUPS", S), ("SOUPM", M), ("SOUPR", R)):
    if f not in A or len(ing) < 2: print(f"R5 {f}: not run"); continue
    best = max(ing, key=lambda a: acc[a]); d = cmp(f, best); n5 += d[0] >= -0.5
    print(f"R5 {f}-best({best}) %+.2f (%d/%d, p=%.2g): {'pass' if d[0] >= -0.5 else 'fail'}" % d)
print(f"R5 families passing: {n5} (predicted 2 of 3)")
