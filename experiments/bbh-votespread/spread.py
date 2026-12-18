"""bbh-votespread: bootstrap spread of BASE PAL maj@k on held halves (see README). python spread.py"""
import gzip, json, os, random, statistics as S
from collections import Counter
H = os.path.dirname(os.path.abspath(__file__)); E = os.path.dirname(H)
BI = os.path.join(E, "bbh-bimodal", "gpu-output"); VP = os.path.join(E, "bbh-votepred", "gpu-output", "eval_VOTE.jsonl")
rng = random.Random(20261218); R = 2000

def vote(xs, r):
    c = Counter(x for x in xs if x)
    if not c: return None
    m = max(c.values()); return r.choice(sorted(a for a, v in c.items() if v == m))

def acc_det(pools, golds):  # original rule: most_common in order
    return 100 * sum((Counter(x for x in p if x).most_common(1) or [(None, 0)])[0][0] == g for p, g in zip(pools, golds)) / len(golds)

def boot(pools, golds, k, reps=R):
    out = []
    for _ in range(reps):
        out.append(100 * sum(vote([rng.choice(p) for _ in range(k)], rng) == g for p, g in zip(pools, golds)) / len(golds))
    return out

bim = {}; ball = {}
for fn in sorted(os.listdir(BI)):
    if fn.startswith("gen_"):
        t = fn[4:-9]; ball[t] = {r["uid"]: r for r in map(json.loads, gzip.open(os.path.join(BI, fn), "rt"))}
        bim[t] = {u: r for u, r in ball[t].items() if r["split"] == "held"}
vp = {}
for r in map(json.loads, open(VP)): vp.setdefault(r["task"], {})[r["uid"]] = r

lines = []; P = lambda s: (print(s), lines.append(s))
P("task | n | sample acc | greedy | maj@8 (orig rule) | sd@4 | sd@8 | mean@8")
sd8 = {}
for t, D in bim.items():
    u = sorted(D); pools = [D[x]["pal"][1:9] for x in u]; golds = [D[x]["gold"] for x in u]
    sa = 100 * sum(a == g for p, g in zip(pools, golds) for a in p) / (8 * len(u))
    gr = 100 * sum(D[x]["pal"][0] == D[x]["gold"] for x in u) / len(u)
    b4, b8 = boot(pools, golds, 4), boot(pools, golds, 8); sd8[t] = S.pstdev(b8)
    P(f"{t} | {len(u)} | {sa:.1f} | {gr:.1f} | {acc_det(pools, golds):.1f} | {S.pstdev(b4):.2f} | {sd8[t]:.2f} | {S.mean(b8):.1f}")
med = S.median(sd8.values()); P(f"P2: median held maj@8 sd over {len(sd8)} tasks = {med:.2f} -> {'PASS' if med >= 2.0 else 'FAIL'} (>=2.0)")

P("\npooled tasks on votepred's held half (= bimodal's TRAIN half; bimodal 8 + votepred 12 = 20/item)")
P("task | n | sample acc bimodal | sample acc votepred | valid(<=5) | maj@8 bim | maj@12 vp | sd@4 | sd@8 | sd@12 | sd@20")
res = {}
for t in sorted(vp):
    u = sorted(set(vp[t]) & set(ball[t])); golds = [vp[t][x]["gold"] for x in u]
    A = [ball[t][x]["pal"][1:9] for x in u]; B = [vp[t][x]["pals"] for x in u]; pools = [a + b for a, b in zip(A, B)]
    sa = 100 * sum(x == g for p, g in zip(A, golds) for x in p) / (8 * len(u)); sb = 100 * sum(x == g for p, g in zip(B, golds) for x in p) / (12 * len(u))
    sds = {k: boot(pools, golds, k) for k in (4, 8, 12, 20)}
    wo = [100 * sum(vote(rng.sample(p, 8), rng) == g for p, g in zip(pools, golds)) / len(golds) for _ in range(R)]
    P(f"  {t}: without-replacement 8-of-20 sd {S.pstdev(wo):.2f} (finite-pool, understates), mean {S.mean(wo):.1f}")
    d = [x - y for x, y in zip(sds[8], boot(pools, golds, 12))]; d.sort()
    lo, hi = d[int(.025 * len(d))], d[int(.975 * len(d)) - 1]
    obs = acc_det(A, golds) - acc_det(B, golds)
    res[t] = dict(valid=abs(sa - sb) <= 5, sd8=S.pstdev(sds[8]), obs=obs, lo=lo, hi=hi)
    P(f"{t} | {len(u)} | {sa:.1f} | {sb:.1f} | {abs(sa-sb)<=5} | {acc_det(A, golds):.1f} | {acc_det(B, golds):.1f} | " +
      " | ".join(f"{S.pstdev(sds[k]):.2f}" for k in (4, 8, 12, 20)) + f"   gap8-12 obs {obs:+.1f}, boot 95% [{lo:+.1f},{hi:+.1f}]")
n = res["navigate"]
P(f"P1: navigate maj@8 sd = {n['sd8']:.2f} -> {'PASS' if n['sd8'] >= 3.0 else 'FAIL'} (>=3.0)")
P(f"P3: navigate gap {n['obs']:+.1f} in [{n['lo']:+.1f},{n['hi']:+.1f}] -> " +
  ("INVALID (runs differ)" if not n["valid"] else ("PASS" if n["lo"] <= n["obs"] <= n["hi"] else "FAIL")))
for s in (3, 5):
    P(f"sd(trained - vote@8) with seed sd {s}: median task {(med**2 + s**2) ** .5:.2f}, navigate {(n['sd8']**2 + s**2) ** .5:.2f}")
open(os.path.join(H, "results.txt"), "w").write("\n".join(lines) + "\n")
