"""math-uopsd verdicts from per-question files. Usage: python analyze.py [dir]  (default gpu-output/)."""
import gzip, json, math, os, sys
from collections import defaultdict
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output")

def load(arm):
    p = os.path.join(D, f"eval_{arm}.jsonl.gz")
    if not os.path.exists(p): return None
    try: return {r["idx"]: r for r in map(json.loads, gzip.open(p, "rt"))}
    except Exception as e: print("bad file", p, repr(e)[:100]); return None

def sign_p(f, b):
    n = f + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(f, b) + 1)) / 2 ** n)

E = {a: load(a) for a in ["BASE", "DPO1", "UOP1", "DPO2", "UOP2", "MAJ8"]}
E = {a: v for a, v in E.items() if v}
if "BASE" not in E: print("no BASE eval"); sys.exit(0)
U = sorted(set.intersection(*[set(v) for v in E.values()]))
acc = lambda a: 100 * sum(E[a][i]["correct"] for i in U) / len(U)
print(f"items {len(U)}; arms {list(E)}")
for a in E:
    r = [E[a][i] for i in U]
    print(f"arm {a:5s} acc {acc(a):5.1f}  unboxed {100*sum(not x['boxed'] for x in r)/len(r):4.1f}%  "
          f"boxed-only acc {100*sum(x['correct'] for x in r if x['boxed'])/max(1,sum(x['boxed'] for x in r)):5.1f}  tok/q {sum(x['ntok'] for x in r)/len(r):.0f}")
for f in sorted(os.listdir(D)):
    if f.startswith("train_log_"):
        L = json.load(open(os.path.join(D, f)))
        print(f"train {L['name']}: n {L['examples']} steps {L['steps']} first40 {L['first40']} last40 {L['last40']} probeKL {L['probe_kl_start']}->{L['probe_kl_end']}"
              + (f"  last/first loss {L['last40'][0]/max(1e-9,L['first40'][0]):.2f}" if L['arm'] == 'UOP' else ""))
if os.path.exists(os.path.join(D, "examples_stats.json")): print("examples", json.load(open(os.path.join(D, "examples_stats.json"))))

def mean(arms): arms = [a for a in arms if a in E]; return (sum(acc(a) for a in arms) / len(arms), arms) if arms else (None, [])
def pooled(xs, ys):
    f = b = 0
    for x, y in zip(xs, ys):
        if x not in E or y not in E: continue
        for i in U:
            cx, cy = E[x][i]["correct"], E[y][i]["correct"]; f += cx and not cy; b += cy and not cx
    return f, b
mU, aU = mean(["UOP1", "UOP2"]); mD, aD = mean(["DPO1", "DPO2"]); B = acc("BASE")
print(f"\nBASE {B:.1f}; UOP mean {mU} over {aU}; DPO mean {mD} over {aD}")
if mU is not None:
    f, b = pooled(aU, ["BASE"] * len(aU)); print(f"P1 UOP-BASE = {mU-B:+.2f} (bar +2.0) -> {'PASS' if mU-B >= 2.0 else 'FAIL'}; pooled fixed/broken {f}/{b} p={sign_p(f,b):.3g}")
if mU is not None and mD is not None:
    f, b = pooled(aU, aD) if len(aU) == len(aD) else (0, 0)
    print(f"P2 UOP-DPO = {mU-mD:+.2f} (bar +1.5) -> {'PASS' if mU-mD >= 1.5 else 'FAIL'}; pooled same-seed {f}/{b} p={sign_p(f,b):.3g}")
if mD is not None: print(f"descr. DPO-BASE = {mD-B:+.2f}")
if mU is not None and "MAJ8" in E:
    M = acc("MAJ8"); print(f"P3 UOP {mU:.1f} vs MAJ8 {M:.1f} - 1 -> {'PASS' if mU >= M - 1 else 'FAIL'}")
print("validity: BASE in 48-63:", 48 <= B <= 63)
lv = defaultdict(lambda: defaultdict(list))
for a in E:
    for i in U: lv[E["BASE"][i]["level"]][a].append(E[a][i]["correct"])
print("per level:", "  ".join(f"{k}: " + " ".join(f"{a} {100*sum(v)/len(v):.0f}" for a, v in lv[k].items()) + f" (n={len(lv[k]['BASE'])})" for k in sorted(lv)))
