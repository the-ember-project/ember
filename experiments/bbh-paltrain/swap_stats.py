"""Exploratory (#66): does training teach the model to delegate swaps to the interpreter?
'swap' = program contains a tuple-swap line  x, y = y, x ; accuracy by style, held-out split."""
import json,re
pat=re.compile(r"^\s*([\w\[\]'\"]+)\s*,\s*([\w\[\]'\"]+)\s*=\s*\2\s*,\s*\1\s*$",re.M)
for arm in ['BASE','S1','S2']:
    rows=[json.loads(l) for l in open(f'gpu-output/eval_{arm}.jsonl')]
    rows=[r for r in rows if r['split']=='held']
    sw=[r for r in rows if pat.search(r['text'])]; ns=[r for r in rows if not pat.search(r['text'])]
    acc=lambda R: 100*sum(r['pal']==r['gold'] for r in R)/max(1,len(R))
    print(f"{arm}: swap-style {100*len(sw)/len(rows):.1f}% (acc {acc(sw):.1f}) | other {len(ns)} (acc {acc(ns):.1f})")
