"""Local analysis for rg-checker-pilot. Gold = rg-recipe gen_answers 'ok' (task verifier). Usage: python analyze.py [checks.jsonl.gz]"""
import gzip, json, os, sys
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
P = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "gpu-output/out/checks.jsonl.gz")
gold = {}
cnt = {}
for l in gzip.open(os.path.join(HERE, "../rg-recipe/gpu-output/out/gen_answers.jsonl.gz")):
    r = json.loads(l); c = Counter(x for x in r["ans"] if x); cnt[r["uid"]] = (r["task"], c, r)
    for a, o in zip(r["ans"], r["ok"]):
        if a: gold[(r["uid"], a)] = o
CH = defaultdict(dict)
for l in gzip.open(P):
    r = json.loads(l); CH[r["uid"]][r["ans"]] = r["v"]
def ver(v, mode):   # verdict of a candidate: 'g' greedy only, 'm' majority of 3 parsed
    if mode == "g": return v[0]
    t, f = v.count(True), v.count(False)
    return True if t > f else False if f > t else None
TASKS = list(dict.fromkeys(t for t, _, _ in cnt.values()))
L = []
# checker accuracy on candidates
for mode in ("g", "m"):
    st = defaultdict(Counter)
    for u, d in CH.items():
        for a, v in d.items():
            x = ver(v, mode); y = gold[(u, a)]; st[cnt[u][0]][(y, x)] += 1
    tot = sum(st.values(), Counter())
    def rates(c):
        pos = c[(True, True)] + c[(True, False)] + c[(True, None)]; neg = c[(False, True)] + c[(False, False)] + c[(False, None)]
        return (c[(True, True)] / max(1, pos), c[(False, False)] / max(1, neg), (c[(True, None)] + c[(False, None)]) / max(1, pos + neg))
    tpr, tnr, nr = rates(tot)
    L.append(f"checker[{mode}] over {sum(tot.values())} candidates: accept-correct {tpr:.2f}, reject-wrong {tnr:.2f}, no verdict {nr:.2f}")
    if mode == "m":
        for t in TASKS:
            a, b, c = rates(st[t]); L.append(f"   {t[:22]:22s} accept-correct {a:.2f} reject-wrong {b:.2f} none {c:.2f} n={sum(st[t].values())}")
# label rules -> pairs (chosen answer, rejected answer); weight = min(4, #chosen samples, #rejected samples); cap 40/task
def rule_pairs(name, mode):
    byt = defaultdict(list)
    for u, (t, c, r) in cnt.items():
        if not c: continue
        lab, v = c.most_common(1)[0]
        others = [(a, n) for a, n in c.items() if a != lab]
        nrej = sum(n for a, n in others)
        d = CH.get(u, {})
        V = {a: ver(d[a], mode) if a in d else None for a in c}
        if name == "LF5":
            if v < 5 or not nrej: continue
            byt[t].append((gold[(u, lab)], min(4, v, nrej)))
        elif name == "CV":   # own-vote label kept only if checker accepts it; rejected = others the checker rejects
            rej = sum(n for a, n in others if V.get(a) is False)
            if v < 5 or V.get(lab) is not True or not rej: continue
            byt[t].append((gold[(u, lab)], min(4, v, rej)))
        elif name == "CHK":  # chosen = most-voted checker-accepted candidate; rejected = checker-rejected candidates
            acc = [(a, n) for a, n in c.most_common(3) if V.get(a) is True]
            rej = sum(n for a, n in c.items() if V.get(a) is False)
            if not acc or not rej: continue
            a, n = acc[0]; byt[t].append((gold[(u, a)], min(4, n, rej)))
    pairs = sum(min(40, sum(w for _, w in x)) for x in byt.values())
    corr = sum(min(40, sum(w for _, w in x)) * sum(w * g for g, w in x) / max(1, sum(w for _, w in x)) for x in byt.values())
    per = {t: (sum(w for _, w in x), round(sum(w * g for g, w in x) / max(1, sum(w for _, w in x)), 2)) for t, x in byt.items()}
    return pairs, corr / max(1, pairs), per
for name, mode in (("LF5", "m"), ("CV", "g"), ("CV", "m"), ("CHK", "g"), ("CHK", "m")):
    n, p, per = rule_pairs(name, mode)
    L.append(f"RULE {name}[{mode}]: capped pairs {n}, pair-weighted precision {p:.3f}")
    L.append("   " + json.dumps(per)[:900])
# consensus trap: unanimous / own-vote-wrong labels the checker rejects
for mode in ("g", "m"):
    w = [(u, c.most_common(1)[0][0]) for u, (t, c, r) in cnt.items() if c and c.most_common(1)[0][1] >= 5]
    wrong = [(u, a) for u, a in w if not gold[(u, a)]]; right = [(u, a) for u, a in w if gold[(u, a)]]
    rw = sum(1 for u, a in wrong if ver(CH[u].get(a, [None] * 3), mode) is False) / max(1, len(wrong))
    rr = sum(1 for u, a in right if ver(CH[u].get(a, [None] * 3), mode) is False) / max(1, len(right))
    L.append(f"own-vote labels (>=5/9): checker[{mode}] rejects {rw:.2f} of {len(wrong)} wrong labels and {rr:.2f} of {len(right)} right ones")
txt = "\n".join(L); print(txt)
if len(sys.argv) == 1: open(os.path.join(HERE, "results.txt"), "w").write(txt + "\n")
