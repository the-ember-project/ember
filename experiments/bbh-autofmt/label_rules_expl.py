"""Exploratory (#85): label-free label rules on the saved train-half samples of the autofmt training job (gen.s*.jsonl.gz):
14 own samples per item (6 AUTO-A with per-sample format, 4 CoT-prompt, 4 PAL-prompt). Compares label precision/coverage of
  PLUR14: plurality of all 14 parsed answers, >=8 votes (the D rule used in train.py)
  ITEMFMT: per item, pool samples by format (code vs text); take the format whose top answer has the higher agreement share
           (top count / parsed count in that format, >=3 parsed); label = its top answer if share >= 0.6
  TASKFMT: per task, pick the format with the higher mean within-format top-answer share over the task's items; label = that
           format's plurality on each item (>=3 parsed, share >= 0.5)
Also reports per task which format TASKFMT picks and the gold accuracy of each format's plurality (oracle check only)."""
import gzip, json, ast, sys
from collections import Counter, defaultdict
L = lambda x: ast.literal_eval(x) if isinstance(x, str) else x
rows = [json.loads(l) for s in (0, 1) for l in gzip.open(f"gpu-output/gen.s{s}.jsonl.gz", "rt")]
def split(r):
    aa, fa, ca, pa = L(r["aa"]), L(r["fa"]), L(r["ca"]), L(r["pa"])
    code = [x for x, f in zip(aa, fa) if f == "P"] + pa; text = [x for x, f in zip(aa, fa) if f != "P"] + ca
    return [x for x in code if x], [x for x in text if x], [x for x in aa + ca + pa if x]
def top(xs):
    c = Counter(xs).most_common(2)
    if not c or (len(c) > 1 and c[0][1] == c[1][1]): return None, 0.0
    return c[0][0], c[0][1] / len(xs)
bytask = defaultdict(list)
for r in rows: bytask[r["task"]].append(r)
res = defaultdict(lambda: defaultdict(lambda: [0, 0]))   # rule -> task -> [labelled, correct]
print(f"{'task':24s} n  | PLUR14 cov/prec | ITEMFMT cov/prec | TASKFMT pick cov/prec | plur-acc code/text")
for t, rs in sorted(bytask.items()):
    sh = {"code": [], "text": []}; acc = {"code": [0, 0], "text": [0, 0]}
    for r in rs:
        code, text, allx = split(r)
        for nm, xs in (("code", code), ("text", text)):
            if len(xs) >= 3:
                a, s = top(xs); sh[nm].append(s); acc[nm][0] += 1; acc[nm][1] += a == r["gold"]
    pick = max(("code", "text"), key=lambda k: sum(sh[k]) / max(1, len(sh[k])) if len(sh[k]) >= 0.2 * len(rs) else -1)
    for r in rs:
        code, text, allx = split(r)
        c = Counter(allx).most_common(2)
        if c and c[0][1] >= 8 and not (len(c) > 1 and c[1][1] == c[0][1]):
            res["PLUR14"][t][0] += 1; res["PLUR14"][t][1] += c[0][0] == r["gold"]
        best = None
        for xs in (code, text):
            if len(xs) >= 3:
                a, s = top(xs)
                if a and s >= 0.6 and (best is None or s > best[1]): best = (a, s)
        if best: res["ITEMFMT"][t][0] += 1; res["ITEMFMT"][t][1] += best[0] == r["gold"]
        xs = code if pick == "code" else text
        if len(xs) >= 3:
            a, s = top(xs)
            if a and s >= 0.5: res["TASKFMT"][t][0] += 1; res["TASKFMT"][t][1] += a == r["gold"]
    f = lambda k: f"{res[k][t][0]/len(rs):.2f}/{res[k][t][1]/max(1,res[k][t][0]):.2f}"
    pa = lambda k: f"{acc[k][1]/max(1,acc[k][0]):.2f}({acc[k][0]})"
    print(f"{t[:24]:24s} {len(rs)} | {f('PLUR14')} | {f('ITEMFMT')} | {pick} {f('TASKFMT')} | {pa('code')} {pa('text')}")
for k in ("PLUR14", "ITEMFMT", "TASKFMT"):
    ts = list(bytask); cov = sum(res[k][t][0] / len(bytask[t]) for t in ts) / len(ts)
    prec = sum(res[k][t][1] / max(1, res[k][t][0]) for t in ts) / len(ts); n = sum(res[k][t][0] for t in ts)
    pooled = sum(res[k][t][1] for t in ts) / max(1, n)
    print(f"{k}: macro coverage {cov:.3f}  macro precision {prec:.3f}  pooled precision {pooled:.3f}  labelled {n}")
