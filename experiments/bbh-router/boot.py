"""Exploratory (added #98 after seeing R1-R3): stratified bootstrap CI of router - S3G macro gap, per seed and seed-mean."""
import random, runpy, sys, io
_o = sys.stdout; sys.stdout = io.StringIO()
g = runpy.run_path("analyze.py")
sys.stdout = _o
pred, gold, task, uids, tasks = g["pred"], g["gold"], g["task"], g["uids"], g["tasks"]
by = {t: [u for u in uids if task[u] == t] for t in tasks}
def gap(sample, arms):
    tot = 0
    for t in tasks:
        U = sample[t]; s3 = sum(pred["S3G"][u] == gold[u] for u in U)
        r = sum(sum(pred[a][u] == gold[u] for u in U) for a in arms) / len(arms)
        tot += 100 * (r - s3) / len(U)
    return tot / len(tasks)
rng = random.Random(98)
for arms in (["R_H1"], ["R_H2"], ["R_H1", "R_H2"]):
    pt = gap(by, arms); bs = []
    for _ in range(2000):
        bs.append(gap({t: [rng.choice(by[t]) for _ in by[t]] for t in tasks}, arms))
    bs.sort()
    print(f"{'+'.join(arms)}: gap {pt:+.2f}, 95% CI [{bs[50]:+.2f}, {bs[1949]:+.2f}], P(gap>=-2) {sum(b>=-2 for b in bs)/len(bs):.2f}")
