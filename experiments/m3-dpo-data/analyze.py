"""Verdicts for m3-dpo-data from per-question files (gpu-output/ or a given folder)."""
import json, math, os, sys, gzip
H = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, "gpu-output")
if not os.path.exists(os.path.join(D, "test_eval_BASE.jsonl")): sys.exit("no results yet")

def load(arm):
    fn = os.path.join(D, f"test_eval_{arm}.jsonl")
    return {r["idx"]: r for r in map(json.loads, open(fn)) if "idx" in r} if os.path.exists(fn) else None

def sign_p(f, b):
    n = f + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(f, b) + 1)) / 2 ** n)

def pair(R, ids, x, y):
    f = sum(R[x][i]["correct"] and not R[y][i]["correct"] for i in ids); b = sum(R[y][i]["correct"] and not R[x][i]["correct"] for i in ids)
    return dict(diff=round(100 * (f - b) / len(ids), 2), fixed=f, broken=b, p=sign_p(f, b))

R = {a: load(a) for a in ["BASE", "SOUPL", "SOUPS", "L1", "L2", "S1", "S2"]}
R = {a: v for a, v in R.items() if v}
ids = sorted(R["BASE"]); n = len(ids)
acc = {a: 100 * sum(v[i]["correct"] for i in ids) / n for a, v in R.items()}
print("n =", n)
for a in R:
    parsed = 100 * sum(R[a][i].get("pred") is not None for i in ids) / n
    print(f"{a:5s} acc {acc[a]:.2f} parsed {parsed:.1f} " + ("" if a == "BASE" else json.dumps(pair(R, ids, a, "BASE"))))
for nm in ["L1", "L2", "S1", "S2"]:
    fn = os.path.join(D, f"train_stats_{nm}.json")
    if os.path.exists(fn): s = json.load(open(fn)); print(f"  {nm} n_q {s.get('n_q')} pairs E {s.get('E')} MIXR prec {s['MIXR']['label_precision_on_pair_q']:.3f}")
v = lambda c: "PASS" if c else "FAIL"
print(f"validity BASE in [68,72]: {v(68 <= acc['BASE'] <= 72)}")
if all(k in R for k in ["L1", "L2", "S1", "S2"]):
    d = (acc["L1"] + acc["L2"] - acc["S1"] - acc["S2"]) / 2
    ds = acc.get("SOUPL", 0) - acc.get("SOUPS", 0)
    print(f"D1 mean(L)-mean(S) {d:+.2f} (>= +1.0) and SOUPL-SOUPS {ds:+.2f} (> 0): {v(d >= 1.0 and ds > 0)}")
    for a, b in [("L1", "S1"), ("L2", "S2"), ("SOUPL", "SOUPS")]:
        if a in R and b in R: print(f"   {a} vs {b}: {json.dumps(pair(R, ids, a, b))}")
if "SOUPL" in R:
    p = pair(R, ids, "SOUPL", "BASE"); print(f"D2 SOUPL-BASE {p['diff']:+.2f} p={p['p']:.2g} (>= +5, p<.01): {v(p['diff'] >= 5 and p['p'] < .01)}")
if all(k in R for k in ["SOUPS", "S1", "S2"]):
    d = acc["SOUPS"] - (acc["S1"] + acc["S2"]) / 2; print(f"D3 SOUPS-mean(S) {d:+.2f} (>= +0.5): {v(d >= 0.5)}")
if all(k in R for k in ["SOUPL", "L1", "L2"]):
    print(f"   (expl.) SOUPL-mean(L) {acc['SOUPL'] - (acc['L1'] + acc['L2']) / 2:+.2f}")
M = {}
for a in ["SOUPL", "BASE"]:
    fn = os.path.join(D, f"test_mix_{a}.jsonl.gz")
    if os.path.exists(fn): M[a] = {r["idx"]: r for r in map(json.loads, gzip.open(fn, "rt"))}
sm = json.load(open(os.path.join(D, "test_mix_summary.json"))) if os.path.exists(os.path.join(D, "test_mix_summary.json")) else {}
for a in M:
    ok = 100 * sum(M[a][i]["correct"] for i in ids if i in M[a]) / n
    print(f"mix7 {a}: acc {ok:.2f} (n={len(M[a])}) summary {json.dumps(sm.get(a, {}))}")
if "SOUPL" in M:
    ok = 100 * sum(M["SOUPL"][i]["correct"] for i in ids if i in M["SOUPL"]) / n
    tok = sm.get("SOUPL", {}).get("mix7_tok_per_q", float("nan"))
    print(f"D4 mix7(SOUPL) {ok:.2f} >= 83.2 at tok/q {tok} <= 1377: {v(ok >= 83.2 and tok <= 1377)}")
if len(M) == 2:
    f = sum(M["SOUPL"][i]["correct"] and not M["BASE"][i]["correct"] for i in ids); b = sum(M["BASE"][i]["correct"] and not M["SOUPL"][i]["correct"] for i in ids)
    d = 100 * (f - b) / n; print(f"D5 mix7(SOUPL)-mix7(BASE) {d:+.2f} ({f}/{b}, p={sign_p(f, b):.2g}) (>= +2, p<.05): {v(d >= 2 and sign_p(f, b) < .05)}")
