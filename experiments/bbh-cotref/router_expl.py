# Exploratory: label-free per-task format router (PAL-trained model vs BASE CoT), from saved outputs only.
# Signal per task (no gold): mean agreement of samples with their plurality answer (None/unparsed counts as disagreement),
# BASE PAL samples (bbh-bimodal, held half) vs BASE CoT samples (cotref maj@7, held half).
import json, gzip, ast, collections, os
D = os.path.dirname(os.path.abspath(__file__))
def L(p):
    op = gzip.open if p.endswith('.gz') else open
    return [json.loads(l) for l in op(p, 'rt')]
def lst(x): return ast.literal_eval(x) if isinstance(x, str) else x
def agree(ans):
    a = [x for x in ans if x not in (None, '')]
    if not a: return 0.0
    return collections.Counter(a).most_common(1)[0][1] / len(ans)
cotv = L(f'{D}/gpu-output/eval_COTV.jsonl'); cotg = {r['uid']: r for r in L(f'{D}/gpu-output/eval_COTG.jsonl')}
G = [{r['uid']: r for r in L(f'{D}/../bbh-gated2/gpu-output/eval_G{i}.jsonl')} for i in (1, 2, 3)]
def ok(r, k): return float(r.get(k) == r['gold'])
def vote(ans):
    a = [x for x in lst(ans) if x not in (None, '')]
    return collections.Counter(a).most_common(1)[0][0] if a else None
tasks = sorted({r['task'] for r in cotv})
rows = []
for t in tasks:
    items = [r for r in cotv if r['task'] == t]
    ca = sum(agree(lst(r['ans'])) for r in items) / len(items)
    p = f'{D}/../bbh-bimodal/gpu-output/gen_{t}.jsonl.gz'
    pa = None
    if os.path.exists(p):
        pr = [r for r in L(p) if r['split'] == 'held']
        pa = sum(agree(lst(r['pal'])) for r in pr) / len(pr)
    gm = sum(sum(float(g[r['uid']]['pal'] == r['gold']) for g in G) / 3 for r in items) / len(items) * 100
    cg = sum(ok(cotg[r['uid']], 'ans') if 'ans' in cotg[r['uid']] else 0 for r in items) / len(items) * 100
    cv = sum(float(vote(r['ans']) == r['gold']) for r in items) / len(items) * 100
    rows.append((t, ca, pa, gm, cg, cv))
print('| task | CoT agree | PAL agree | G mean | CoT-G | CoT-V7 | route |')
tot = collections.defaultdict(float); n = 0
for t, ca, pa, gm, cg, cv in rows:
    route = 'n/a' if pa is None else ('PAL' if pa > ca else 'CoT')
    print(f'| {t[:28]} | {ca:.2f} | {pa if pa is None else round(pa,2)} | {gm:.1f} | {cg:.1f} | {cv:.1f} | {route} |')
    if pa is None: continue
    n += 1
    tot['G'] += gm; tot['CoT-G'] += cg; tot['CoT-V7'] += cv
    tot['route(G|CoT-G)'] += gm if route == 'PAL' else cg
    tot['route(G|CoT-V7)'] += gm if route == 'PAL' else cv
    tot['oracle(G|CoT-G)'] += max(gm, cg)
print(f'macro over {n} tasks with PAL samples:', {k: round(v / n, 1) for k, v in tot.items()})
