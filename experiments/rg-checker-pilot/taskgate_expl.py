"""Exploratory (#104): label-free TASK gate. Per task, rate at which checker[m] accepts the own-vote (>=5/9) label
(no gold used for the gate). Keep LF5 pairs only from tasks whose acceptance rate >= thr. Gold used only to score."""
import sys, os
sys.argv = [sys.argv[0], os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output/out/checks.jsonl.gz")]
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyze.py")).read())
_, _, per = rule_pairs("LF5", "m")
acc = {}
for t in TASKS:
    xs = [ver(CH[u].get(c.most_common(1)[0][0], [None]*3), "m") for u, (tt, c, r) in cnt.items() if tt == t and c and c.most_common(1)[0][1] >= 5]
    acc[t] = (sum(x is True for x in xs) / max(1, len(xs)), sum(x is False for x in xs) / max(1, len(xs)), len(xs))
print(f"{'task':24s} acc  rej  nlab  LF5pairs prec")
for t in sorted(TASKS, key=lambda t: -acc[t][0]):
    p = per.get(t, (0, float('nan')))
    print(f"{t[:24]:24s} {acc[t][0]:.2f} {acc[t][1]:.2f} {acc[t][2]:4d}  {p[0]:4d}  {p[1]}")
for thr in (0.3, 0.4, 0.5, 0.6, 0.7):
    keep = [t for t in per if acc[t][0] >= thr]
    n = sum(min(40, per[t][0]) for t in keep); c = sum(min(40, per[t][0]) * per[t][1] for t in keep)
    print(f"gate acc>={thr}: tasks {len(keep)}, capped pairs {n}, pair-weighted precision {c/max(1,n):.3f}")
for thr in (0.2, 0.3, 0.4):
    keep = [t for t in per if acc[t][1] <= thr]
    n = sum(min(40, per[t][0]) for t in keep); c = sum(min(40, per[t][0]) * per[t][1] for t in keep)
    print(f"gate rej<={thr}: tasks {len(keep)}, capped pairs {n}, pair-weighted precision {c/max(1,n):.3f}")
