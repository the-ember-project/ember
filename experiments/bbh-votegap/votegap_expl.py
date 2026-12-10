# Exploratory: does label-free PAL-DPO lift held-out greedy up to (and not beyond) the untrained model's own vote level?
# For each (experiment, task, prompt): train-half untrained greedy & plurality vote of the 11 samples (from saved gen rows),
# held-out BASE greedy and trained greedy (mean of seeds) from eval files. Predicted trained = BASE_held + (vote - greedy)_train.
import json, gzip
from collections import Counter, defaultdict
E = "../"
def load(p): return [json.loads(l) for l in (gzip.open(p, "rt") if p.endswith(".gz") else open(p))]
def plur(xs):
    c = Counter(x for x in xs if x)
    return c.most_common(1)[0][0] if c else None
def gen_stats(exp):
    by = defaultdict(list)
    for r in load(f"{E}{exp}/gpu-output/gen_answers.jsonl.gz"): by[r["task"]].append(r)
    return {t: (100 * sum(r["pal"][0] == r["gold"] for r in R) / len(R), 100 * sum(plur(r["pal"][1:]) == r["gold"] for r in R) / len(R), len(R)) for t, R in by.items()}
def acc(exp, arm, task, split="held"):
    R = [r for r in load(f"{E}{exp}/gpu-output/eval_{arm}.jsonl") if r["task"] == task and r.get("split", "held") == split]
    return (100 * sum(r["pal"] == r["gold"] for r in R) / len(R), len(R)) if R else (None, 0)
T3 = ["tracking_shuffled_objects_three_objects", "tracking_shuffled_objects_five_objects", "tracking_shuffled_objects_seven_objects"]
rows = []  # (label, exp, gen-task, base arm, trained arms)
for t in T3: rows.append((t[:30] + " P0", "bbh-paltrain", t, "BASE", ["S1", "S2"]))
for t, a in [("web_of_lies", "W"), ("object_counting", "O"), ("geometric_shapes", "G"), ("dyck_languages", "D")]:
    rows.append((t + " P0", "bbh-palnew", t, "BASE", [a + "1", a + "2"]))
rows.append(("object_counting N (palcount)", "bbh-palcount", "object_counting", "BASE_N", ["N1", "N2"]))
rows.append(("object_counting N (colorfix)", "bbh-colorfix", "object_counting", "BASE_N", ["N3", "N4"]))
rows.append(("colored_objects P0 (colorfix)", "bbh-colorfix", "reasoning_about_colored_objects", "BASE_P0", ["F1", "F2"]))
print(f"{'task':34s} {'g_tr':>5s} {'v_tr':>5s} {'gap':>5s} | {'base_h':>6s} {'pred':>5s} {'trained_h':>9s} {'gain':>5s} {'tr-pred':>7s}")
out = []
for lab, exp, t, b, arms in rows:
    G = gen_stats(exp)
    if t not in G: print(lab, "no gen"); continue
    g, v, n = G[t]; bh, nh = acc(exp, b, t)
    tr = [acc(exp, a, t)[0] for a in arms]; tr = [x for x in tr if x is not None]
    if bh is None or not tr: print(lab, "missing eval"); continue
    m = sum(tr) / len(tr); pred = bh + (v - g)
    out.append(dict(task=lab, greedy_train=g, vote_train=v, gap=v - g, base_held=bh, pred=pred, trained_held=m, seeds=tr, gain=m - bh, resid=m - pred))
    print(f"{lab:34s} {g:5.1f} {v:5.1f} {v-g:+5.1f} | {bh:6.1f} {pred:5.1f} {m:9.1f} {m-bh:+5.1f} {m-pred:+7.1f}  seeds={['%.1f'%x for x in tr]}")
import statistics as S
gaps = [o["gap"] for o in out]; gains = [o["gain"] for o in out]
def rank(x): s = sorted(range(len(x)), key=lambda i: x[i]); r = [0]*len(x); [r.__setitem__(i, k) for k, i in enumerate(s)]; return r
def pear(a, b):
    ma, mb = S.mean(a), S.mean(b); return sum((x-ma)*(y-mb) for x, y in zip(a, b)) / (sum((x-ma)**2 for x in a) * sum((y-mb)**2 for y in b)) ** .5
print("n rows", len(out), "Pearson(gap,gain) %.2f Spearman %.2f" % (pear(gaps, gains), pear(rank(gaps), rank(gains))))
print("mean |trained - pred| %.1f ; mean (trained - pred) %+.1f" % (S.mean(abs(o["resid"]) for o in out), S.mean(o["resid"] for o in out)))
json.dump(out, open("votegap_expl.json", "w"), indent=1)
