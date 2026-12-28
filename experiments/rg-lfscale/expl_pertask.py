# Exploratory (#108): per-task own-vote label precision / approx LF pair counts on the 180-item gen, vs accuracy change.
import gzip, json, re
from collections import Counter
MINV = 5
rows = [json.loads(l) for p in (0, 1) for l in gzip.open(f"gpu-output/out/gen_answers_p{p}.jsonl.gz", "rt")]
acc = {}
for l in open("results.txt"):
    f = l.split()
    if len(f) == 10 and f[1].isdigit(): acc[l[:15].strip()] = [int(x) for x in f[1:]]
by = {}
for r in rows:
    c = Counter(x for x in r["ans"] if x)
    t = r["task"]; d = by.setdefault(t, Counter())
    d["items"] += 1
    if not c: continue
    lab, v = c.most_common(1)[0]
    if v < MINV: continue
    nrj = sum(1 for x in r["ans"] if x is not None and x != lab)
    if nrj == 0: continue
    right = r["ok"][r["ans"].index(lab)]
    npair = min(4, v, nrj)
    d["pairs"] += npair; d["right"] += npair * right
print(f"{'task':16s} items pairs~ prec  dAcc(LFbig-LF)")
for t, d in by.items():
    a = acc.get(t[:15]); dacc = (a[7] + a[8]) / 2 - (a[1] + a[2]) / 2 if a else float('nan')
    print(f"{t[:16]:16s} {d['items']:5d} {min(120,d['pairs']):5d} {d['right']/max(1,d['pairs']):.2f} {dacc:+6.1f}")
