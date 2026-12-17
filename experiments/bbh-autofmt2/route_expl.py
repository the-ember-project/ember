import gzip,json,collections,glob
E={a:{json.loads(l)['uid']:json.loads(l) for l in gzip.open(f'gpu-output/eval_{a}.jsonl.gz','rt')} for a in ['BASE','R1','R2','F1','F2']}
def acc(a,t):
    R=[r for r in E[a].values() if r['task']==t]; return 100*sum(r['ans']==r['gold'] for r in R)/len(R)
tasks=sorted({r['task'] for r in E['BASE'].values()})
import re
txt=[l for l in open('analysis.txt') if l.startswith('R picks')][0]
picks=dict(re.findall(r"'([^']+)': '(code|text)'",txt))
def pk(t):
    for k,v in picks.items():
        if t.startswith(k): return v
    return None
tot=[];rows=[]
for s in ['R1','R2']:
    m=[]
    for t in tasks:
        p=pk(t); m.append(acc(s,t) if p=='code' else acc('BASE',t))
    tot.append(sum(m)/len(m))
print('routed (code-picked tasks -> R, else BASE):',[round(x,1) for x in tot],'BASE',round(sum(acc('BASE',t) for t in tasks)/len(tasks),1))
print('unpicked tasks:',[t for t in tasks if pk(t) is None])
# oracle per task best of BASE/R mean
o=sum(max(acc('BASE',t),(acc('R1',t)+acc('R2',t))/2) for t in tasks)/len(tasks); print('oracle BASE/Rmean',round(o,1))
