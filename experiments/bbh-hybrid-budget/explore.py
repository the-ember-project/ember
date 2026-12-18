"""Exploratory (#89, after seeing results.txt): why HG2 > HG4; PAL weight / tie-rule variants. Not confirmatory."""
import runpy, io, contextlib
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path("budget.py")
uids, task, gold, tasks, COTV, PALS, vote = (g[k] for k in ("uids", "task", "gold", "tasks", "COTV", "PALS", "vote"))
from run import IN, OUT, NEW
def macro(p, ts): return sum(100 * sum(p[u] == gold[u] for u in uids if task[u] == t) / sum(task[u] == t for u in uids) for t in ts) / len(ts)
ON = [t for t in OUT + NEW if t in tasks]
rows = []
for s, P in PALS.items():
    arms = {"PAL greedy alone": {u: P[u]["pal"] for u in uids},
            "HG2 (1 CoT + PAL w2)": {u: vote(COTV[u]["ans"][:1], P[u]["pals"][:1]) for u in uids},
            "HG4 w2 (ties->CoT)": {u: vote(COTV[u]["ans"][:3], P[u]["pals"][:1]) for u in uids},
            "HG4 w2.5": {u: vote(COTV[u]["ans"][:3], P[u]["pals"][:1], 2.5) for u in uids},
            "HG4 w3.5 (PAL unless abstain)": {u: vote(COTV[u]["ans"][:3], P[u]["pals"][:1], 3.5) for u in uids},
            "HG4' 2 CoT + 2 PAL w2": {u: vote(COTV[u]["ans"][:2], P[u]["pals"][:2]) for u in uids},
            "HG10 w2.5": {u: vote(COTV[u]["ans"][:7], P[u]["pals"][:3], 2.5) for u in uids}}
    for a, p in arms.items(): rows.append(f"{s} {a}: ALL22 {macro(p, tasks):.1f}  IN6 {macro(p, IN):.1f}  OUTNEW16 {macro(p, ON):.1f}")
    ab = sum(P[u]["pal"] is None for u in uids if task[u] in ON) / sum(task[u] in ON for u in uids)
    rows.append(f"{s} PAL greedy abstain rate OUTNEW16 {100 * ab:.1f}%")
print("\n".join(rows)); open("explore.txt", "w").write("\n".join(rows) + "\n")
