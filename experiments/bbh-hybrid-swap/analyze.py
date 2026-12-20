"""bbh-hybrid-swap analysis. Usage: python analyze.py [output_dir]  (default gpu-output/). Writes results.txt in this folder."""
import json, math, os, sys, glob, gzip
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from run import IN, OUT, NEW
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "gpu-output")
def L(p):
    f = os.path.join(D, p)
    if not os.path.exists(f): return None
    return {r["uid"]: r for r in map(json.loads, gzip.open(f, "rt"))}
COTV = {r["uid"]: r for f in sorted(glob.glob(os.path.join(D, "eval_COTV.s*.jsonl.gz"))) for r in map(json.loads, gzip.open(f, "rt"))}
PALS = {a: L(f"eval_{a}.jsonl.gz") for a in ("BASE", "G1", "G2")}
SEEDS = [s for s in ("G1", "G2") if PALS[s]]
uids = [u for u in COTV if all(u in PALS[a] for a in ["BASE"] + SEEDS)]
task = {u: COTV[u]["task"] for u in uids}; gold = {u: COTV[u]["gold"] for u in uids}
tasks = [t for t in IN + OUT + NEW if any(task[u] == t for u in uids)]
SETS = {"ALL22": tasks, "IN6": [t for t in IN if t in tasks], "OUTNEW16": [t for t in OUT + NEW if t in tasks],
        "IN4x": [t for t in IN if t in tasks and t not in ("boolean_expressions", "multistep_arithmetic_two")]}  # review 12-20: drop tasks votepred picked on these items

def vote(cot, pal, w=2.0):
    c = Counter()
    for x in cot:
        if x: c[x] += 1
    for x in pal:
        if x: c[x] += w
    return c.most_common(1)[0][0] if c else None
def sign_p(f, b):
    n = f + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(f, b) + 1)) / 2 ** n)
def macro(p, ts): return sum(100 * sum(p[u] == gold[u] for u in uids if task[u] == t) / sum(task[u] == t for u in uids) for t in ts) / len(ts)

pred, tok = {}, {}
for k in (1, 4, 10):
    pred[f"CV{k}"] = {u: vote(COTV[u]["ans"][:k], []) for u in uids}; tok[f"CV{k}"] = sum(sum(COTV[u]["ntok"][:k]) for u in uids) / len(uids)
ARMS = {"HG2": (1, 1, 2.0), "HG4w2": (3, 1, 2.0), "HG4w25": (3, 1, 2.5), "HG4p": (2, 2, 2.0)}   # (n CoT, n PAL, w)
for s in ["BASE"] + SEEDS:
    P = PALS[s]; pred[f"PAL_{s}"] = {u: P[u]["pal"] for u in uids}
    if s == "BASE": continue
    for name, (nc, npal, w) in ARMS.items():
        pred[f"{name}_{s}"] = {u: vote(COTV[u]["ans"][:nc], P[u]["pals"][:npal], w) for u in uids}
        tok[f"{name}_{s}"] = sum(sum(COTV[u]["ntok"][:nc]) + sum(P[u]["ntoks"][:npal]) for u in uids) / len(uids)
M = {st: {a: macro(p, ts) for a, p in pred.items()} for st, ts in SETS.items()}
for st in SETS:
    for name in list(ARMS) + ["PAL"]: M[st][f"{name}"] = sum(M[st][f"{name}_{s}"] for s in SEEDS) / len(SEEDS)

out = [f"items {len(uids)} (validity >=2600), tasks {len(tasks)}, trained seeds {SEEDS}"]
cu = sum(x is None for u in uids for x in COTV[u]["ans"]) / sum(len(COTV[u]["ans"]) for u in uids)
bu = sum(PALS["BASE"][u]["pal"] is None for u in uids if task[u] in IN) / max(1, sum(task[u] in IN for u in uids))
out.append(f"validity: CoT sample unparsed {100*cu:.1f}% (<=25), BASE PAL greedy unparsed on IN {100*bu:.1f}% (<=20)")
for s in SEEDS:
    f = os.path.join(D, f"train_log_{s}.json")
    if os.path.exists(f): j = json.load(open(f)); out.append(f"train {s}: steps {j.get('steps')}, last (dpo, nll, pair-acc, logratio margin) {j.get('last')}")
for st in SETS: out.append(f"{st}: " + ", ".join(f"{a} {v:.1f}" for a, v in sorted(M[st].items())))
out.append("mean tokens/item: " + ", ".join(f"{a} {v:.0f}" for a, v in tok.items()))
for s in SEEDS:
    for h in ("HG2", "HG4p"):
        a, b = pred[f"{h}_{s}"], pred["CV10"]
        f = sum(a[u] == gold[u] and b[u] != gold[u] for u in uids); bk = sum(a[u] != gold[u] and b[u] == gold[u] for u in uids)
        out.append(f"pooled {h}_{s} vs CV10: fixed {f} broken {bk} p={sign_p(f, bk):.3g}")
out.append("per-task HG2 mean - CV10: " + ", ".join(f"{t[:14]} {sum(macro(pred[f'HG2_{s}'], [t]) for s in SEEDS)/len(SEEDS) - macro(pred['CV10'], [t]):+.1f}" for t in tasks))
A, I, O = M["ALL22"], M["IN6"], M["OUTNEW16"]
V = [("P1 HG2-CV10 ALL22", A, "HG2", "CV10", 3.0), ("P2 HG4p-CV10 ALL22", A, "HG4p", "CV10", 4.0),
     ("P3 HG4w25-HG4w2 ALL22", A, "HG4w25", "HG4w2", 1.5), ("P4 G-BASE PAL greedy IN6", I, "PAL", "PAL_BASE", 10.0),
     ("P5 HG2-CV10 OUTNEW16", O, "HG2", "CV10", -2.0)]
for name, S, h, b, thr in V:
    x = S[h] - S[b]; sd = "/".join(f"{S[f'{h}_{s}'] - S[b]:+.1f}" for s in SEEDS)
    out.append(f"{name} = {x:+.1f} (>= {thr:+.1f}): {'PASS' if x >= thr else 'FAIL'}  [seeds {sd}]")
X = M["IN4x"]; out.append(f"P4b (secondary, added #92 before results) G-BASE PAL greedy IN4x (no boolean/multistep) = {X['PAL'] - X['PAL_BASE']:+.1f} (>= +10.0): {'PASS' if X['PAL'] - X['PAL_BASE'] >= 10 else 'FAIL'}")
print("\n".join(out))
if len(sys.argv) == 1: open(os.path.join(HERE, "results.txt"), "w").write("\n".join(out) + "\n")
