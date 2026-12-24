"""#100 exploratory re-analysis: PAL vs CoT on the items PAL parsed; hybrid; pooled vote. Run: python explore.py"""
import gzip,json
from collections import Counter,defaultdict
ld=lambda f:{r['uid']:r for r in (json.loads(l) for l in gzip.open('gpu-output/out/'+f,'rt'))}
Pg,Cg,Cs,Ps=ld('sPg.jsonl.gz'),ld('sCg.jsonl.gz'),ld('sCs.jsonl.gz'),ld('sPs.jsonl.gz')
S=defaultdict(lambda:[0,0,0,0,0,0])
for u,p in Pg.items():
  c=Cg[u]; g=p['gold']; s=S[p['cat']]
  if p['ans'][0]:
    s[0]+=1; s[1]+=p['ans'][0]==g; s[2]+=c['ans'][0]==g
  hyb=p['ans'][0] or c['ans'][0]; s[3]+=hyb==g
  votes=[a for a in c['ans']+Cs[u]['ans']+Pg[u]['ans']+Ps[u]['ans'] if a]
  v=Counter(votes).most_common(1)[0][0] if votes else None; s[4]+=v==g
  vc=[a for a in c['ans']+Cs[u]['ans'] if a]; vc=Counter(vc).most_common(1)[0][0] if vc else None; s[5]+=vc==g
print('cat nparsed PALacc_parsed CoTacc_same | hybrid(PAL else CoT) | vote(C5+P5) | CoTmaj5')
T=[0]*6
for k,s in sorted(S.items()):
  print(f"{k[:12]:12s} {s[0]:3d} {100*s[1]/max(s[0],1):5.1f} {100*s[2]/max(s[0],1):5.1f} | {2.5*s[3]:5.1f} | {2.5*s[4]:5.1f} | {2.5*s[5]:5.1f}")
  for i in range(6):T[i]+=s[i]
print('ALL',T[0],round(100*T[1]/T[0],1),round(100*T[2]/T[0],1),round(T[3]/5.6,1),round(T[4]/5.6,1),round(T[5]/5.6,1))
