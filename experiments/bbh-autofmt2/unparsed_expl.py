import gzip,json,collections,sys
sys.path.insert(0,'.')
import run as R
from concurrent.futures import ThreadPoolExecutor
rows=[json.loads(l) for l in gzip.open('gpu-output/eval_R1.jsonl.gz','rt')]
un=[r for r in rows if r['ans'] is None and r['fmt']=='P']
outs=list(ThreadPoolExecutor(8).map(lambda r:R.run_code(r['text']),un))
c=collections.Counter()
ex=collections.defaultdict(list)
for r,o in zip(un,outs):
    k='empty/crash' if not o else 'nonoption'
    c[k]+=1; ex[k].append((r['task'][:12],r['gold'],o[-60:]))
print(c)
import random; random.seed(1)
for e in random.sample(ex['nonoption'],12): print(e)
