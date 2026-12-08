# Exploratory (session #67): per-task unmatched rates, informative-label fraction, and per-task sign tests (held-out).
import json, gzip, collections
from math import comb
def sign_p(a,b):
    n=a+b; k=min(a,b)
    return min(1.0, 2*sum(comb(n,i) for i in range(k+1))/2**n) if n else 1.0
ev={a:{} for a in ['BASE','T','M1','M2']}
for a in ev:
    for l in open(f'gpu-output/eval_{a}.jsonl'):
        r=json.loads(l); ev[a][(r['uid'],r['split'])]=r
gen={}
for l in gzip.open('gpu-output/gen_answers.jsonl.gz','rt'):
    r=json.loads(l); gen[r['uid']]=r
tasks=sorted({u.split(':')[0] for u,_ in ev['BASE']})
print('task | held unmatched% B/T/M1/M2 | held gain M1,M2 (fix/brk,p) | train: lab-correct&greedy-wrong % , lab-correct&greedy-right %')
for t in tasks:
    keys=[k for k in ev['BASE'] if k[0].startswith(t+':') and k[1]=='held']
    um=[100*sum(ev[a][k]['pal'] is None for k in keys)/len(keys) for a in ev]
    gs=[]
    for a in ['M1','M2']:
        f=sum(ev[a][k]['pal']==ev[a][k]['gold'] and ev['BASE'][k]['pal']!=ev['BASE'][k]['gold'] for k in keys)
        b=sum(ev[a][k]['pal']!=ev[a][k]['gold'] and ev['BASE'][k]['pal']==ev['BASE'][k]['gold'] for k in keys)
        gs.append(f"{f}/{b} p={sign_p(f,b):.2f}")
    tk=[k for k in ev['BASE'] if k[0].startswith(t+':') and k[1]=='train']
    inf=ok=0
    for k in tk:
        g=gen.get(k[0]); 
        if not g: continue
        c=collections.Counter(x for x in g['pal'] if x)
        if not c: continue
        lab,n=c.most_common(1)[0]
        if n>=6 and lab==g['gold']:
            if ev['BASE'][k]['pal']==g['gold']: ok+=1
            else: inf+=1
    print(f"{t[:30]:30s} | {' / '.join(f'{x:.0f}' for x in um)} | {' ; '.join(gs)} | {100*inf/len(tk):.0f} , {100*ok/len(tk):.0f}")
