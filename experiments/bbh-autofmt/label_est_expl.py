import glob,gzip,json,os
from collections import Counter
H="experiments/bbh-autofmt"; HY="experiments/bbh-hybrid"
A=[r for f in sorted(glob.glob(H+"/gpu-output/auto.s*.jsonl.gz")) for r in map(json.loads,gzip.open(f,"rt"))]
L=lambda p:{r["uid"]:r for r in map(json.loads,open(p))}
PALB=L(HY+"/run1-output/eval_BASE.jsonl")
COTV={r["uid"]:r for f in glob.glob(HY+"/gpu-output/eval_COTV.s*.jsonl.gz") for r in map(json.loads,gzip.open(f,"rt"))}
def lab(xs,minv):
    c=Counter(x for x in xs if x).most_common(2)
    if not c or c[0][1]<minv or (len(c)>1 and c[1][1]==c[0][1]): return None
    return c[0][0]
res={}
for name,fn,minv in [("auto6",lambda r:r["s"],3),("cot4pal3",lambda r:COTV[r["uid"]]["ans"][:4]+PALB[r["uid"]]["pals"],3),("cot4pal3+auto6",lambda r:COTV[r["uid"]]["ans"][:4]+PALB[r["uid"]]["pals"]+r["s"],4)]:
  M=[];cov=[];prec=[]
  for t in dict.fromkeys(r["task"] for r in A):
    Hd=[r for r in A if r["task"]==t and r["split"]=="held" and r["uid"] in COTV and r["uid"] in PALB]
    ls=[lab(fn(r),minv) for r in Hd]
    M.append(100*sum(l==r["gold"] for l,r in zip(ls,Hd))/len(Hd))
    c=[(l,r) for l,r in zip(ls,Hd) if l]; cov.append(len(c)/len(Hd)); prec.append(sum(l==r["gold"] for l,r in c)/max(1,len(c)))
  print(name,"macro label-acc(abst=wrong) %.1f cov %.2f prec %.3f"%(sum(M)/len(M),sum(cov)/len(cov),sum(prec)/len(prec)))
print("--- thresholds (pooled over all items)")
for name,fn,n in [("auto6",lambda r:r["s"],6),("cot4pal3",lambda r:COTV[r["uid"]]["ans"][:4]+PALB[r["uid"]]["pals"],7),("cot4pal4ish+auto6",lambda r:COTV[r["uid"]]["ans"][:4]+PALB[r["uid"]]["pals"]+r["s"],13)]:
  Hd=[r for r in A if r["split"]=="held" and r["uid"] in COTV and r["uid"] in PALB]
  for fr in (0.43,0.57,0.7):
    ls=[lab(fn(r),max(2,round(fr*n))) for r in Hd]; c=[(l,r) for l,r in zip(ls,Hd) if l]
    tasks_ok=Counter(r["task"] for l,r in c)
    print(name,fr,"cov %.2f prec %.3f ntasks>=10items %d"%(len(c)/len(Hd),sum(l==r["gold"] for l,r in c)/len(c),sum(v>=10 for v in tasks_ok.values())))
