"""bbh-q3base analysis: per-task table, macro, unparsed %, tokens, verdicts Q1-Q3 (see README Prediction)."""
import gzip, json, os, sys
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "gpu-output", "out")
S3G = os.path.join(HERE, "..", "bbh-router-3b", "gpu-output", "out3b", "eval_S3G.jsonl.gz")

def load(p):
    try: return {r["uid"]: r for r in (json.loads(l) for l in gzip.open(p, "rt"))}
    except Exception as e: print("missing/broken", p, repr(e)[:80]); return None

arms = {"S3G(Qwen2.5-3B C)": load(S3G)}
for k in ("q17C", "q17P", "q4C", "q4P"):
    arms[k] = load(os.path.join(OUT, f"eval_{k}.jsonl.gz"))
arms = {k: v for k, v in arms.items() if v}
uids = sorted(set.intersection(*[set(v) for v in arms.values()])) if arms else []
tasks = sorted({u.split(":")[0] for u in uids})
def acc(rows, us, key="ans"): return 100 * sum(rows[u][key] == rows[u]["gold"] for u in us) / max(1, len(us))
per = {k: {t: acc(v, [u for u in uids if u.startswith(t + ":")]) for t in tasks} for k, v in arms.items()}
macro = {k: sum(p.values()) / max(1, len(p)) for k, p in per.items()}
print(f"items {len(uids)} tasks {len(tasks)}")
print(f"{'arm':20s} macro unpars%  cap  mean_tok")
for k, v in arms.items():
    nt = [v[u]["ntok"] for u in uids]; lim = 512 if k.endswith("P") else 1024
    print(f"{k:20s} {macro[k]:5.1f} {100*sum(v[u]['ans'] is None for u in uids)/len(uids):6.1f} {sum(n >= lim for n in nt):4d} {sum(nt)/len(nt):8.0f}")
for k in ("q17P", "q4P"):
    if k in arms:
        m1 = sum(acc(arms[k], [u for u in uids if u.startswith(t + ":")], "ans_first") for t in tasks) / len(tasks)
        print(f"{k} first-block runner macro {m1:.1f} (REPL runner is primary)")
print("\nper-task accuracy (%)")
print(f"{'task':40s}" + "".join(f"{k[:8]:>9s}" for k in arms))
for t in tasks: print(f"{t:40s}" + "".join(f"{per[k][t]:9.1f}" for k in arms))
print("\nVERDICTS (confirmatory)")
s3 = macro.get("S3G(Qwen2.5-3B C)")
if "q17C" in macro and s3 is not None:
    d = macro["q17C"] - s3; print(f"Q1 q17C − S3G = {d:+.1f} (>= −2.0): {'PASS' if d >= -2.0 else 'FAIL'}")
if "q17C" in macro and "q4C" in macro:
    d = macro["q4C"] - macro["q17C"]; print(f"Q2 q4C − q17C = {d:+.1f} (>= +5.0): {'PASS' if d >= 5.0 else 'FAIL'}")
if "q17C" in macro and "q17P" in macro:
    big = [t for t in tasks if per["q17P"][t] - per["q17C"][t] >= 10]
    print(f"Q3 tasks with q17P − q17C >= +10: {len(big)} (>= 3): {'PASS' if len(big) >= 3 else 'FAIL'} {big}")
    orc = sum(max(per["q17P"][t], per["q17C"][t]) for t in tasks) / len(tasks)
    print(f"desc: per-task best-format ceiling q17 = {orc:.1f} (vs q17C {macro['q17C']:.1f}"
          + (f", q4C {macro['q4C']:.1f}" if "q4C" in macro else "") + ")")
if "q4C" in macro and "q4P" in macro:
    orc4 = sum(max(per["q4P"][t], per["q4C"][t]) for t in tasks) / len(tasks); print(f"desc: q4 best-format ceiling {orc4:.1f}")
