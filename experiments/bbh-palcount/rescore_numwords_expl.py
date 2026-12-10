# Exploratory rescoring (not pre-registered): parse_pal fails to map integer program outputs ("0") to number-word
# options ("(A) zero"). Rescore colored_objects arms with that mapping added; also report sign tests.
import json, re, sys, gzip
sys.argv = ["x"]
from collections import Counter
import run as R
W = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen".split()
Q = {u: q for u, t, s, q, g in R.load_items(125) if t.startswith("reasoning")}
def p2(q, out, task):
    x = R.parse_pal(q, out, task)
    if x is not None or not out: return x
    last = out.strip().splitlines()[-1].strip().strip(".'\"")
    if re.fullmatch(r"-?\d+(\.0+)?", last):
        v = int(float(last))
        if 0 <= v < len(W):
            hit = [L for L, t in R.options(q) if t.lower().strip(".") == W[v]]
            if len(hit) == 1: return f"({hit[0]})"
    return None
def load(a, split):
    return {r["uid"]: r for r in map(json.loads, open(f"gpu-output/eval_{a}.jsonl")) if r["uid"] in Q and r["split"] == split}
for split in ("held", "train"):
    base = load("BASE_P0", split); acc = {}
    for a in ("BASE_P0", "BASE_N", "C1", "C2"):
        rs = load(a, split)
        ok = {u: p2(Q[u], r["out"], r["task"]) == r["gold"] for u, r in rs.items()}
        um = sum(p2(Q[u], r["out"], r["task"]) is None for u, r in rs.items()) / len(rs)
        old = sum(r["pal"] == r["gold"] for r in rs.values()) / len(rs)
        acc[a] = ok
        line = f"{split} {a}: old {100*old:.1f} -> numword {100*sum(ok.values())/len(ok):.1f} unmatched {100*um:.1f}%"
        if a != "BASE_P0":
            f = sum(ok[u] and not acc['BASE_P0'][u] for u in ok); b = sum(acc['BASE_P0'][u] and not ok[u] for u in ok)
            line += f" | vs BASE_P0 {f}/{b} p={R.sign_p(f, b):.3g}"
        print(line)
# label stats on gen (train half) with the new mapping is not possible: gen file stores parsed answers only
