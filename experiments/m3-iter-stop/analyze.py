"""m3-iter-stop analysis: S1-S5 + validity for one chain. Usage: analyze.py [gpu-output dir]"""
import json, os, glob, sys
from math import comb
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output")
def bt(f, b):
    n = f + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(f, b) + 1)) / 2 ** n)
def load(tag, arm):
    p = os.path.join(D, f"{tag}eval_{arm}.jsonl")
    return {r["idx"]: r for r in map(json.loads, open(p))} if arm and os.path.exists(p) else None
def acc(T): return 100 * sum(r["correct"] for r in T.values()) / len(T)
def hits(T): return sum(r["ntok"] >= 510 for r in T.values())
def cmp(X, Y):
    f = sum(X[i]["correct"] and not Y[i]["correct"] for i in X); b = sum(Y[i]["correct"] and not X[i]["correct"] for i in X)
    return 100 * (f - b) / len(X), f, b, bt(f, b)
pk = json.load(open(os.path.join(D, "picks.json")))
p1, p2, pc = (pk.get(t, {}).get("pick") for t in ("mon1_", "mon2_", "monC_"))
logs = {}
for p in glob.glob(os.path.join(D, "train_log_*.json")): logs.update(json.load(open(p)))
for t in ("mon1_", "mon2_", "monC_"):
    if t in pk: print(t, "pick", pk[t]["pick"], {k: round(100 * v, 2) for k, v in pk[t]["scores"].items()})
for nm, lg in logs.items(): print(nm, "steps", lg.get("steps"), "of", lg.get("total"), "ckpt margins", lg.get("ckpt_margin"), "n pairs", lg.get("n"))
for p in sorted(glob.glob(os.path.join(D, "train_stats_*.json"))):
    st = json.load(open(p)); m = st.get("MIXR", {}); print(os.path.basename(p), "n_q", st.get("n_q"), "pairs", m.get("pairs"), "label_prec", m.get("label_precision_on_pair_q"), "chosen/rej tok", m.get("chosen_ntok"), m.get("rejected_ntok"))
B = load("test1_", "BASE"); R1 = load("test1_", p1) if p1 != "BASE" else B
R1m = load("test2_", "BASE"); R2 = load("test2_", p2) if p2 != "BASE" else R1m; R2f = load("test2_", "R2")
C = load("testC_", pc) if pc and pc != "BASE" else B
arms = dict(BASE=B, R1p=R1, R1m=R1m, R2p=R2, R2final=R2f, Cp=C)
for k, T in arms.items():
    if T: print(f"{k:8s} {acc(T):6.2f} hits {hits(T):4d} tok {sum(r['ntok'] for r in T.values())/len(T):5.0f} parsed {100*sum(r['pred'] is not None for r in T.values())/len(T):.1f}"
                + ("" if k == "BASE" else " vs BASE %+.2f (%d/%d p=%.2g)" % cmp(T, B)))
V = {}
V["BASE 68-72"] = 68 <= acc(B) <= 72
if R1m and R1: V["merge |R1m-R1p|<=1"] = abs(acc(R1m) - acc(R1)) <= 1.0
V["R1p != BASE"] = p1 != "BASE"
print("VALIDITY", V)
S = {}
d, f, b, p = cmp(R1, B); S["S1 R1p-BASE>=+2 p<.05"] = (d >= 2 and p < .05, round(d, 2), p)
if R2:
    d, f, b, p = cmp(R2, R1); S["S2 R2p-R1p>=+1"] = (d >= 1.0, round(d, 2), f, b, round(p, 4))
    S["S4 R2p>=R1p-0.5"] = (d >= -0.5, round(d, 2))
    S["S5 R2p hits<=60"] = (hits(R2) <= 60, hits(R2))
    if C is not None: d, f, b, p = cmp(R2, C); S["S3 R2p-Cp>=+1"] = (d >= 1.0, round(d, 2), f, b, round(p, 4))
for k, v in S.items(): print(k, v)
json.dump(dict(picks={k: v["pick"] for k, v in pk.items()}, S={k: list(v) for k, v in S.items()}, V=V), open(os.path.join(D, "verdict.json"), "w"), indent=1)
