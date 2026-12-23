"""Exploratory (#98): how many probe items per task does the label-free router need? Route from agreement on k random items
(two PAL adapters vs pairwise agreement of 10 CoT samples), apply to all items; 200 random draws per k."""
import random, runpy, sys, io, itertools
_o = sys.stdout; sys.stdout = io.StringIO(); g = runpy.run_path("analyze.py"); sys.stdout = _o
pred, gold, task, uids, tasks, H, COTV, M, macro, pair_agree = (g[k] for k in "pred gold task uids tasks H COTV M macro pair_agree".split())
full = g["route"]; by = {t: [u for u in uids if task[u] == t] for t in tasks}
rng = random.Random(981)
for k in (5, 10, 20, 40):
    ms, agree = [], []
    for _ in range(200):
        r = {}
        for t in tasks:
            U = rng.sample(by[t], k)
            ac = sum(pair_agree(COTV[u]["ans"][:10]) for u in U) / k
            ap = sum(H["H1"][u]["pal"] is not None and H["H1"][u]["pal"] == H["H2"][u]["pal"] for u in U) / k
            r[t] = "PAL" if ap > ac else "COT"
        agree.append(sum(r[t] == full[t] for t in tasks))
        ms.append(sum(macro({u: pred[f"HG_{s}"][u] if r[task[u]] == "PAL" else pred["CV10"][u] for u in uids}) for s in ("H1", "H2")) / 2)
    ms.sort()
    print(f"k={k:2d}: mean macro {sum(ms)/len(ms):.1f} [5%,95%] [{ms[10]:.1f},{ms[189]:.1f}] (full-route 58.1, S3G {M['S3G']:.1f}); same route as full on {sum(agree)/len(agree):.1f}/22 tasks")
