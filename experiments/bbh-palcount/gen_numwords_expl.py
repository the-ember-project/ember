# Exploratory: colored_objects train-half gen samples (P0, 12 samples) re-parsed with the number-word mapping.
import json, gzip, sys
sys.argv = ["x"]
from collections import Counter
exec(open("rescore_numwords_expl.py").read().split("def load(")[0])
G = [json.loads(l) for l in gzip.open("gpu-output/gen_answers.jsonl.gz", "rt") if l.startswith('{"uid": "reasoning')]
for name, P in (("old", lambda r: r["pal"]), ("numword", lambda r: [p2(Q[r["uid"]], o, r["task"]) for o in r["pal_outs"]])):
    n = len(G); samp = maj = cov = prec = 0
    for r in G:
        a = P(r); c = Counter(x for x in a if x)
        samp += sum(x == r["gold"] for x in a) / len(a)
        if c:
            l, v = c.most_common(1)[0]; maj += l == r["gold"]
            if v >= 6: cov += 1; prec += l == r["gold"]
    print(f"{name}: n={n} sample {100*samp/n:.1f} maj {100*maj/n:.1f} cov(>=6/12) {cov/n:.3f} prec {prec/max(1,cov):.3f}")
