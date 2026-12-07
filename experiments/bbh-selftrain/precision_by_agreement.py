import json,gzip,collections
rows=[json.loads(l) for l in gzip.open(__import__('os').path.join(__import__('os').path.dirname(__file__) or '.','gpu-output/gen_answers.jsonl.gz'),'rt')]
print(len(rows))
for fam in ['tracking','logical']:
  R=[r for r in rows if r['task'].startswith(fam)]
  for name,f in [('cot+pal',lambda r:r['cot']+r['pal']),('pal',lambda r:r['pal']),('cot',lambda r:r['cot']),('pal x2+cot',lambda r:r['cot']+r['pal']*2)]:
    out=[]
    for th in [0.3,0.5,0.6,0.7,0.8,0.9]:
      cov=cor=0
      for r in R:
        v=[x for x in f(r) if x]; 
        if not v: continue
        a,c=collections.Counter(v).most_common(1)[0]
        n=len(f(r))
        if c/n>=th: cov+=1; cor+=(a==r['gold'])
      out.append(f"th{th}:cov{cov/len(R):.2f}/prec{(cor/max(cov,1)):.2f}")
    print(fam,name,' '.join(out))
  # per-question: fraction of CoT samples correct
  import statistics
  print(fam,'cot sample acc',statistics.mean(sum(x==r['gold'] for x in r['cot'])/8 for r in R),'pal sample acc',statistics.mean(sum(x==r['gold'] for x in r['pal'])/5 for r in R))
