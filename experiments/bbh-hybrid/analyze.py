"""bbh-hybrid analysis (written #81 before results). Usage: python analyze.py [gpu-output dir]"""
import json, math, os, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import IN, OUT, NEW
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output")
import glob, gzip
R1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run1-output")   # run 2 (#82) returns only the COTV shards
def _p(p): return os.path.join(D, p) if os.path.exists(os.path.join(D, p)) or len(sys.argv) > 1 else os.path.join(R1, p)
L = lambda p: {r["uid"]: r for r in map(json.loads, open(_p(p)))}
COTG = L("eval_COTG.jsonl")
if os.path.exists(os.path.join(D, "eval_COTV.jsonl")): COTV = L("eval_COTV.jsonl")
else: COTV = {r["uid"]: r for f in sorted(glob.glob(os.path.join(D, "eval_COTV.s*.jsonl.gz"))) for r in map(json.loads, gzip.open(f, "rt"))}
PALS = {a: L(f"eval_{a}.jsonl") for a in ("BASE", "G1", "G2") if os.path.exists(_p(f"eval_{a}.jsonl"))}
uids = [u for u in COTV if all(u in P for P in PALS.values())]
print(f"items {len(uids)} (COTV {len(COTV)})")

def vote(cot, pal, w=2):
    c = Counter()
    for x in cot:
        if x: c[x] += 1
    for x in pal:
        if x: c[x] += w
    return c.most_common(1)[0][0] if c else None

def sign_p(f, b):
    n = f + b
    if n == 0: return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(f, b) + 1)) / 2 ** n)

pred = defaultdict(dict)   # arm -> uid -> answer
for u in uids:
    cv = COTV[u]["ans"]
    pred["COT_G"][u] = COTG[u]["ans"]; pred["CV10"][u] = vote(cv, []); pred["CV7"][u] = vote(cv[:7], [])
    for a, P in PALS.items():
        pred[f"PAL_{a}"][u] = P[u]["pal"]
        pred[f"H{'B' if a == 'BASE' else a}"][u] = vote(cv[:7], P[u]["pals"])
task = {u: COTV[u]["task"] for u in uids}; gold = {u: COTV[u]["gold"] for u in uids}
tasks = [t for t in IN + OUT + NEW if any(task[u] == t for u in uids)]
acc = {a: {t: 100 * sum(pred[a][u] == gold[u] for u in uids if task[u] == t) / sum(task[u] == t for u in uids) for t in tasks} for a in pred}
arms = ["COT_G", "CV7", "CV10", "PAL_BASE", "PAL_G1", "PAL_G2", "HB", "HG1", "HG2"]
arms = [a for a in arms if a in acc]
print("| task | n | " + " | ".join(arms) + " | PAL unparsed G1 |")
for t in tasks:
    n = sum(task[u] == t for u in uids)
    unp = 100 * sum(x is None for u in uids if task[u] == t for x in PALS.get("G1", PALS.get("BASE", {})).get(u, {}).get("pals", [])) / (3 * n)
    print(f"| {t[:28]} | {n} | " + " | ".join(f"{acc[a][t]:.1f}" for a in arms) + f" | {unp:.0f} |")
SETS = {"ALL22": tasks, "IN6": [t for t in IN if t in tasks], "OUT6": [t for t in OUT if t in tasks], "NEW10": [t for t in NEW if t in tasks],
        "OUT+NEW16": [t for t in OUT + NEW if t in tasks]}
M = {s: {a: sum(acc[a][t] for t in ts) / max(1, len(ts)) for a in arms} for s, ts in SETS.items()}
for s in SETS:
    hg = (M[s].get("HG1", 0) + M[s].get("HG2", 0)) / 2
    print(f"{s} macro: " + ", ".join(f"{a} {M[s][a]:.1f}" for a in arms) + f", HG mean {hg:.1f}")
# validity
cap = 100 * sum(COTG[u]["ntok"] >= 1020 for u in uids) / len(uids)
capv = 100 * sum(n >= 1020 for u in uids for n in COTV[u]["ntok"]) / (10 * len(uids))
unp = {t: 100 * sum(COTG[u]["ans"] is None for u in uids if task[u] == t) / sum(task[u] == t for u in uids) for t in tasks}
unpv = {t: 100 * sum(x is None for u in uids if task[u] == t for x in COTV[u]["ans"]) / (10 * sum(task[u] == t for u in uids)) for t in tasks}
print(f"CoT greedy cap {cap:.1f}%, samples cap {capv:.1f}%; max unparsed greedy {max(unp.values()):.1f}% ({max(unp, key=unp.get)}), "
      f"samples {max(unpv.values()):.1f}% ({max(unpv, key=unpv.get)})")
for a in ("G1", "G2"):
    if f"PAL_{a}" in M["IN6"]: print(f"validity {a}: IN6 PAL greedy gain {M['IN6'][f'PAL_{a}'] - M['IN6']['PAL_BASE']:+.1f} (>= +10)")
tok = {"CV10": sum(sum(COTV[u]["ntok"]) for u in uids) / len(uids)}
for a, P in PALS.items(): tok[f"H{'B' if a == 'BASE' else a}"] = sum(sum(COTV[u]["ntok"][:7]) + sum(P[u]["ntoks"]) for u in uids) / len(uids)
print("mean tokens per item:", {k: round(v) for k, v in tok.items()})
for a in ("HG1", "HG2", "HB"):
    if a not in pred: continue
    for b in ("CV10",) + (("HB",) if a != "HB" else ()):
        f = sum(pred[a][u] == gold[u] and pred[b][u] != gold[u] for u in uids); bk = sum(pred[a][u] != gold[u] and pred[b][u] == gold[u] for u in uids)
        print(f"pooled {a} vs {b}: fixed {f} broken {bk} p={sign_p(f, bk):.3g}")
if "HG1" in M["ALL22"] and "HG2" in M["ALL22"]:
    hg = {s: (M[s]["HG1"] + M[s]["HG2"]) / 2 for s in SETS}
    V = {}
    V["H1"] = hg["ALL22"] - M["ALL22"]["CV10"]
    V["H2"] = hg["ALL22"] - M["ALL22"]["HB"]
    h3 = [M["NEW10"][a] - M["NEW10"]["CV10"] for a in ("HG1", "HG2")]
    V["H4"] = hg["OUT+NEW16"] - M["OUT+NEW16"]["CV10"]
    print(f"H1 HG - CV10 ALL22 = {V['H1']:+.1f} (>= +5): {'PASS' if V['H1'] >= 5 else 'FAIL'}")
    print(f"H2 HG - HB ALL22 = {V['H2']:+.1f} (>= +3): {'PASS' if V['H2'] >= 3 else 'FAIL'}")
    print(f"H3 NEW10 HG_s - CV10 = {h3[0]:+.1f}, {h3[1]:+.1f} (both >= -1): {'PASS' if min(h3) >= -1 else 'FAIL'}")
    print(f"H4 OUT+NEW16 HG - CV10 = {V['H4']:+.1f} (>= +2): {'PASS' if V['H4'] >= 2 else 'FAIL'}")
