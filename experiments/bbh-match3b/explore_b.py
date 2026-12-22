"""Exploratory (#95, after B1-B3 were scored): hybrid with k CoT samples + job-B trained PAL greedy; per-task deltas."""
import sys, os; sys.argv = ["x"]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyze.py")).read().split("M = {st")[0])
o = []
for k in (1, 3, 5, 10):
    for w in (2.0, 3.5):
        r = {}
        for s in BS:
            P = BP[s]; p = {u: vote(COTV[u]["ans"][:k], [P[u]["pal"]], w) for u in uids}
            r[s] = {st: macro(p, ts) for st, ts in SETS.items()}
        t = sum(sum(COTV[u]["ntok"][:k]) + BP[BS[0]][u].get("ntok", 0) for u in uids) / len(uids)
        o.append(f"HG k={k} w={w}: " + ", ".join(f"{st} {sum(r[s][st] for s in BS)/len(BS):.1f}" for st in SETS) + f" | tok/item ~{t:.0f}")
cv = {k: {u: vote(COTV[u]["ans"][:k], []) for u in uids} for k in (5, 10)}
o.append("S3G ALL22 %.1f" % macro(pred["S3G"], tasks))
def m2(prefix, t): return sum(macro(pred[f"{prefix}_{s}"], [t]) for s in BS) / len(BS)
o.append("per-task (PAL22 - PAL_BASE | PAL22 - swapG PAL | HG2_22 - S3G):")
for t in tasks:
    sw = sum(macro({u: SWP[g][u]["pal"] for u in uids}, [t]) for g in ("G1", "G2")) / 2
    o.append(f"  {t[:28]:28s} {m2('PAL22', t) - macro(pred['PAL_BASE'], [t]):+6.1f} {m2('PAL22', t) - sw:+6.1f} {m2('HG2_22', t) - macro(pred['S3G'], [t]):+6.1f}")
print("\n".join(o)); open(os.path.join(HERE, "explore_b.txt"), "w").write("\n".join(o) + "\n")
# ceiling checks: per-task best of 1.5B methods (post-hoc oracle routing), and pass@10 of CoT samples
best = {}
for t in tasks:
    cands = {a: macro(pred[a], [t]) for a in ("CV10", "PAL_BASE", "HG2swap_G1", "HG2swap_G2") + tuple(f"{p}_{s}" for p in ("PAL22", "HG2_22") for s in BS)}
    best[t] = max(cands.values())
o2 = [f"post-hoc per-task best 1.5B method macro: ALL22 {sum(best.values())/len(tasks):.1f}, OUTNEW16 {sum(best[t] for t in SETS['OUTNEW16'])/16:.1f}  (S3G {macro(pred['S3G'], tasks):.1f}, {macro(pred['S3G'], SETS['OUTNEW16']):.1f})"]
p10 = {u: gold[u] if gold[u] in COTV[u]["ans"][:10] else None for u in uids}
o2.append(f"1.5B CoT pass@10: ALL22 {macro(p10, tasks):.1f}, OUTNEW16 {macro(p10, SETS['OUTNEW16']):.1f}")
print("\n".join(o2)); open(os.path.join(HERE, "explore_b.txt"), "a").write("\n".join(o2) + "\n")
