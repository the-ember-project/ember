# Exploratory: candidate predictors of single-task PAL-DPO gain, from saved gen samples (train half). MINV=7 of 12? read from run.py
import json, gzip, re, sys
from collections import Counter
MINV = 6  # as in run.py (MINV env default 6)
def lab(r):
    c = Counter(x for x in r["pal"] if x)
    if not c: return None
    l, v = c.most_common(1)[0]; return l if v >= MINV else None
def stats(path, tasks=None):
    rows = [json.loads(l) for l in gzip.open(path, "rt")]
    by = {}
    for r in rows: by.setdefault(r["task"], []).append(r)
    out = {}
    for t, R in by.items():
        if tasks and t not in tasks: continue
        n = len(R); C = [(r, lab(r)) for r in R if lab(r)]
        cov = len(C) / n
        g_cov = sum(r["pal"][0] == r["gold"] for r, l in C) / max(1, len(C))
        prec = sum(l == r["gold"] for r, l in C) / max(1, len(C))
        dis = sum(r["pal"][0] != l for r, l in C) / n            # label-free: covered & greedy != vote
        eg = cov * (prec - g_cov)                                 # label-using expected gain
        out[t] = dict(n=n, cov=round(cov, 3), prec=round(prec, 3), greedy_cov=round(g_cov, 3), D=round(dis, 3), EG=round(100 * eg, 1))
    return out
print("MINV", MINV)
for p, ts in [("bbh-paltrain/gpu-output/gen_answers.jsonl.gz", None), ("bbh-palnew/gpu-output/gen_answers.jsonl.gz", None),
              ("bbh-paltransfer/gpu-output/gen_answers.jsonl.gz", None)]:
    print(p)
    for t, s in stats(p, ts).items(): print(" ", t[:32].ljust(32), s)
