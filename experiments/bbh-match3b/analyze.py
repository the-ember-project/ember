"""bbh-match3b analysis (A1/A2 now; B1-B3 once job B output exists). Usage: python analyze.py. Writes results.txt."""
import json, math, os, sys, glob, gzip
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from run import IN, OUT, NEW
SW = os.path.join(HERE, "..", "bbh-hybrid-swap", "gpu-output"); D3 = os.path.join(HERE, "jobA-output", "out3b")  # restored from commit dcff721 (job B overwrote gpu-output/)
def L(d, p):
    f = os.path.join(d, p)
    if not os.path.exists(f): f = f[:-3]   # job B writes plain .jsonl
    if not os.path.exists(f): return None
    op = gzip.open if f.endswith(".gz") else open
    return {r["uid"]: r for r in map(json.loads, op(f, "rt"))}
COTV = {r["uid"]: r for f in sorted(glob.glob(os.path.join(SW, "eval_COTV.s*.jsonl.gz"))) for r in map(json.loads, gzip.open(f, "rt"))}
SWP = {a: L(SW, f"eval_{a}.jsonl.gz") for a in ("BASE", "G1", "G2")}
S3G, S3P, S3S = (L(D3, f"eval_{a}.jsonl.gz") for a in ("S3G", "S3P", "S3S"))
BD = os.path.join(HERE, "gpu-output")  # job B outputs (eval_H1/H2) if present
BP = {s: L(BD, f"eval_{s}.jsonl.gz") for s in ("H1", "H2")}; BS = [s for s in BP if BP[s]]
uids = [u for u in COTV if all(u in x for x in [SWP["BASE"], SWP["G1"], SWP["G2"], S3G, S3P, S3S] + [BP[s] for s in BS])]
task = {u: COTV[u]["task"] for u in uids}; gold = {u: COTV[u]["gold"] for u in uids}
tasks = [t for t in IN + OUT + NEW if any(task[u] == t for u in uids)]
SETS = {"ALL22": tasks, "IN6": [t for t in IN if t in tasks], "OUTNEW16": [t for t in OUT + NEW if t in tasks]}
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
pred["CV10"] = {u: vote(COTV[u]["ans"][:10], []) for u in uids}; tok["CV10"] = sum(sum(COTV[u]["ntok"][:10]) for u in uids) / len(uids)
pred["CV1"] = {u: COTV[u]["ans"][0] for u in uids}
pred["PAL_BASE"] = {u: SWP["BASE"][u]["pal"] for u in uids}
for s in ("G1", "G2"):
    P = SWP[s]; pred[f"HG2swap_{s}"] = {u: vote(COTV[u]["ans"][:1], P[u]["pals"][:1]) for u in uids}
    tok[f"HG2swap_{s}"] = sum(COTV[u]["ntok"][0] + P[u]["ntoks"][0] for u in uids) / len(uids)
for s in BS:
    P = BP[s]; pred[f"HG2_22_{s}"] = {u: vote(COTV[u]["ans"][:1], [P[u]["pal"]]) for u in uids}
    pred[f"PAL22_{s}"] = {u: P[u]["pal"] for u in uids}
pred["S3G"] = {u: S3G[u]["ans"] for u in uids}; tok["S3G"] = sum(S3G[u]["ntok"] for u in uids) / len(uids)
pred["S3P"] = {u: S3P[u]["pal"] for u in uids}
pred["S3SV4"] = {u: vote(S3S[u]["ans"], []) for u in uids}
pred["H3B"] = {u: vote(S3S[u]["ans"][:1], [S3P[u]["pal"]]) for u in uids}; tok["H3B"] = sum(S3S[u]["ntok"][0] + S3P[u]["ntok"] for u in uids) / len(uids)
M = {st: {a: macro(p, ts) for a, p in pred.items()} for st, ts in SETS.items()}
for st in SETS:
    M[st]["HG2swap"] = (M[st]["HG2swap_G1"] + M[st]["HG2swap_G2"]) / 2
    if BS: M[st]["HG2_22"] = sum(M[st][f"HG2_22_{s}"] for s in BS) / len(BS); M[st]["PAL22"] = sum(M[st][f"PAL22_{s}"] for s in BS) / len(BS)
out = [f"items {len(uids)}, tasks {len(tasks)}, job B seeds {BS}"]
u3 = sum(S3G[u]["ans"] is None for u in uids) / len(uids); cap = sum(S3G[u]["ntok"] >= 1020 for u in uids) / len(uids)
up = sum(S3P[u]["pal"] is None for u in uids) / len(uids)
out.append(f"validity: S3G unparsed {100*u3:.1f}% (<=25), S3G cap hits {100*cap:.1f}%, S3P unparsed {100*up:.1f}%")
for s in BS:
    f = os.path.join(BD, f"train_log_{s}.json")
    if os.path.exists(f): j = json.load(open(f)); out.append(f"train {s}: steps {j.get('steps')}, pairs {j.get('stats', {}).get('pairs', j.get('stats'))}, last (dpo,nll,acc,margin) {j.get('last')} (validity: pairs>=300, margin<25)")
for s in BS: out.append(f"{s} PAL greedy unparsed {100*sum(BP[s][u]['pal'] is None for u in uids)/len(uids):.1f}%")
for st in SETS: out.append(f"{st}: " + ", ".join(f"{a} {v:.1f}" for a, v in sorted(M[st].items())))
out.append("mean tokens/item: " + ", ".join(f"{a} {v:.0f}" for a, v in tok.items()))
def pooled(a, b):
    f = sum(pred[a][u] == gold[u] and pred[b][u] != gold[u] for u in uids); bk = sum(pred[a][u] != gold[u] and pred[b][u] == gold[u] for u in uids)
    return f"pooled {a} vs {b}: fixed {f} broken {bk} p={sign_p(f, bk):.3g}"
for a, b in [("HG2swap_G1", "S3G"), ("HG2swap_G2", "S3G"), ("S3G", "CV10"), ("H3B", "S3G")] + [(f"HG2_22_{s}", "S3G") for s in BS]: out.append(pooled(a, b))
out.append("per-task HG2swap - S3G: " + ", ".join(f"{t[:14]} {macro(pred['HG2swap_G1'], [t])/2 + macro(pred['HG2swap_G2'], [t])/2 - macro(pred['S3G'], [t]):+.1f}" for t in tasks))
A = M["ALL22"]
V = [("A1 HG2swap-S3G ALL22", "HG2swap", "S3G", -2.0), ("A2 S3G-CV10 ALL22", "S3G", "CV10", 0.0)]
if BS: V += [("B1 HG2_22-S3G ALL22", "HG2_22", "S3G", -2.0), ("B3 HG2_22-S3G ALL22", "HG2_22", "S3G", 0.0)]
for name, h, b, thr in V: out.append(f"{name} = {A[h]-A[b]:+.1f} (>= {thr:+.1f}): {'PASS' if A[h]-A[b] >= thr else 'FAIL'}")
if BS: O = M["OUTNEW16"]; out.append(f"B2 HG2_22-HG2swap OUTNEW16 = {O['HG2_22']-O['HG2swap']:+.1f} (>= +2.0): {'PASS' if O['HG2_22']-O['HG2swap'] >= 2 else 'FAIL'}")
print("\n".join(out)); open(os.path.join(HERE, "results.txt"), "w").write("\n".join(out) + "\n")
