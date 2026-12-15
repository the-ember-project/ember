# Exploratory: per-item plurality vote over BASE CoT maj@7 samples + G1-G3 PAL greedy answers (weights w for each PAL answer).
import json, ast, collections, os
D = os.path.dirname(os.path.abspath(__file__))
L = lambda p: [json.loads(l) for l in open(p)]
cotv = L(f'{D}/gpu-output/eval_COTV.jsonl')
G = [{r['uid']: r for r in L(f'{D}/../bbh-gated2/gpu-output/eval_G{i}.jsonl')} for i in (1, 2, 3)]
for w in (1, 2, 3):
    acc = collections.defaultdict(list)
    for r in cotv:
        c = collections.Counter()
        for x in ast.literal_eval(r['ans']) if isinstance(r['ans'], str) else r['ans']:
            if x: c[x] += 1
        for g in G:
            x = g[r['uid']]['pal']
            if x: c[x] += w
        v = c.most_common(1)[0][0] if c else None
        acc[r['task']].append(float(v == r['gold']))
    per = {t: 100 * sum(a) / len(a) for t, a in acc.items()}
    print(f'w={w} macro12 {sum(per.values())/len(per):.1f}  ' + ' '.join(f'{t[:6]}:{v:.0f}' for t, v in sorted(per.items())))
