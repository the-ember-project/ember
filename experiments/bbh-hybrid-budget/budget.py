"""bbh-hybrid-budget: hybrid vote at small generation budgets, from bbh-hybrid's saved outputs. Usage: python budget.py"""
import json, math, os, sys, glob, gzip
from collections import Counter
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bbh-hybrid")
sys.path.insert(0, H)
from run import IN, OUT, NEW
R1 = os.path.join(H, "run1-output")
L = lambda p: {r["uid"]: r for r in map(json.loads, open(os.path.join(R1, p)))}
COTV = {r["uid"]: r for f in sorted(glob.glob(os.path.join(H, "gpu-output", "eval_COTV.s*.jsonl.gz"))) for r in map(json.loads, gzip.open(f, "rt"))}
PALS = {a: L(f"eval_{a}.jsonl") for a in ("G1", "G2")}
uids = [u for u in COTV if all(u in P for P in PALS.values())]
task = {u: COTV[u]["task"] for u in uids}; gold = {u: COTV[u]["gold"] for u in uids}
tasks = [t for t in IN + OUT + NEW if any(task[u] == t for u in uids)]

def vote(cot, pal, w=2):
    c = Counter()
    for x in cot:
        if x: c[x] += 1
    for x in pal:
        if x: c[x] += w
    return c.most_common(1)[0][0] if c else None

def sign_p(f, b):
    n = f + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(f, b) + 1)) / 2 ** n)

CFG = {2: (1, 1), 4: (3, 1), 6: (4, 2), 10: (7, 3)}   # k -> (n CoT samples, n PAL answers)
pred, tok = {}, {}
for k in (1, 2, 4, 6, 10):
    pred[f"CV{k}"] = {u: vote(COTV[u]["ans"][:k], []) for u in uids}
    tok[f"CV{k}"] = sum(sum(COTV[u]["ntok"][:k]) for u in uids) / len(uids)
for k, (nc, npal) in CFG.items():
    for s, P in PALS.items():
        pred[f"HG{k}_{s}"] = {u: vote(COTV[u]["ans"][:nc], P[u]["pals"][:npal]) for u in uids}
        tok[f"HG{k}_{s}"] = sum(sum(COTV[u]["ntok"][:nc]) + sum(P[u]["ntoks"][:npal]) for u in uids) / len(uids)
acc = {a: {t: 100 * sum(pred[a][u] == gold[u] for u in uids if task[u] == t) / sum(task[u] == t for u in uids) for t in tasks} for a in pred}
SETS = {"ALL22": tasks, "IN6": [t for t in IN if t in tasks], "OUTNEW16": [t for t in OUT + NEW if t in tasks]}
M = {s: {a: sum(acc[a][t] for t in ts) / len(ts) for a in acc} for s, ts in SETS.items()}
for s in SETS:
    for k in CFG: M[s][f"HG{k}"] = (M[s][f"HG{k}_G1"] + M[s][f"HG{k}_G2"]) / 2
out = [f"items {len(uids)}, tasks {len(tasks)}"]
for s in SETS:
    out.append(f"{s}: " + ", ".join(f"{a} {M[s][a]:.1f}" for a in sorted(M[s], key=lambda a: (a[:2], int(a[2:].split('_')[0]), a))))
out.append("mean tokens/item: " + ", ".join(f"{a} {v:.0f}" for a, v in tok.items()))
for s in ("G1", "G2"):
    for b in ("CV10", "CV4"):
        a = f"HG4_{s}"
        f = sum(pred[a][u] == gold[u] and pred[b][u] != gold[u] for u in uids); bk = sum(pred[a][u] != gold[u] and pred[b][u] == gold[u] for u in uids)
        out.append(f"pooled {a} vs {b}: fixed {f} broken {bk} p={sign_p(f, bk):.3g}")
out.append("per-task HG4 mean - CV4: " + ", ".join(f"{t[:14]} {(acc['HG4_G1'][t] + acc['HG4_G2'][t]) / 2 - acc['CV4'][t]:+.1f}" for t in tasks))
A = M["ALL22"]; O = M["OUTNEW16"]
v = [("P1 HG4-CV4 ALL22", A, "HG4", "CV4", 6), ("P2 HG4-CV10 ALL22", A, "HG4", "CV10", 5),
     ("P3 HG2-CV10 ALL22", A, "HG2", "CV10", 0), ("P4 HG4-CV4 OUTNEW16", O, "HG4", "CV4", 2)]
for name, S, h, b, thr in v:
    x = S[h] - S[b]
    out.append(f"{name} = {x:+.1f} (>= {thr:+d}): {'PASS' if x >= thr else 'FAIL'}  [seeds {S[h + '_G1'] - S[b]:+.1f}/{S[h + '_G2'] - S[b]:+.1f}]")
print("\n".join(out))
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.txt"), "w").write("\n".join(out) + "\n")
