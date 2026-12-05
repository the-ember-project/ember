import gzip,json,itertools,sys
sys.path.insert(0,'experiments/m5-stop')
D='experiments/m5-stop/gpu-output/'
def vote(c):
    s={}
    for v in c:
        if v is None: continue
        k=round(v,4); s[k]=s.get(k,0)+1
    return max(s,key=lambda k:s[k]) if s else None
def same(a,b): return a is not None and b is not None and abs(a-b)<1e-4
S=json.load(open(D+'test_mix_summary.json'))
for arm in ['BASE','S1_s40','S2_s40','SOUP']:
    rows=[json.loads(l) for l in gzip.open(D+f'test_mix_{arm}.jsonl.gz')]
    gnt={}
    for l in open(D+f'test_eval_{arm}.jsonl'):
        r=json.loads(l)
        if 'idx' in r: gnt[r['idx']]=r['ntok']
    ct=S[arm]['cot_tok_per_q']/4; pt=S[arm]['pal_tok_per_q']/5
    n=len(rows); out=[]
    for g in (0,1):
        for kc in range(5):
            for kp in range(6):
                if g+kc+kp==0: continue
                acc=0; tok=0; tokes=0
                for r in rows:
                    seq=([('g',r['greedy'])] if g else [])+[('c',x) for x in r['cot'][:kc]]+[('p',x) for x in r['pal'][:kp]]
                    v=vote([x for _,x in seq]); acc+=same(v,r['gold'])
                    cost=lambda t: gnt[r['idx']] if t=='g' else (ct if t=='c' else pt)
                    tok+=sum(cost(t) for t,_ in seq)
                    # lossless stop, PAL first then greedy then CoT; conservative strict-lead rule
                    order=[s for s in seq if s[0]=='p']+[s for s in seq if s[0]!='p']
                    used=0
                    for j,(t,x) in enumerate(order):
                        used+=cost(t); rem=len(order)-j-1
                        c={}
                        for _,y in order[:j+1]:
                            if y is not None: c[round(y,4)]=c.get(round(y,4),0)+1
                        vals=sorted(c.values(),reverse=True)+[0,0]
                        if vals[0]>vals[1]+rem: break
                    tokes+=used
                out.append((acc/n*100,g,kc,kp,tok/n,tokes/n))
    out.sort(reverse=True)
    print(arm,'top configs: acc g kc kp tok tok_es')
    for o in out[:6]: print('  %.2f g%d c%d p%d %.0f %.0f'%o)
    best_in=[o for o in out if o[5]<=1377][:1]; print('  best with ES tok<=1377:', '%.2f g%d c%d p%d %.0f %.0f'%best_in[0])
    orc=sum(any(same(x,r['gold']) for x in [r['greedy']]+r['cot']+r['pal']) for r in rows)/n*100
    print('  oracle(any of 10) %.1f'%orc)
