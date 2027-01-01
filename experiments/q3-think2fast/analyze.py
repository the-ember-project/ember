"""q3-think2fast analysis: P1-P3 + validity from per-item eval files (gpu-output/out or argv[1])."""
import gzip, json, os, sys, glob, math
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "gpu-output", "out")

def sign_p(f, b):
    n = f + b
    if n == 0: return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(f, b) + 1)) / 2 ** n)

E = {}
for p in sorted(glob.glob(os.path.join(D, "eval_*.jsonl.gz"))):
    try: E[os.path.basename(p)[5:-9]] = {r["uid"]: r for r in map(json.loads, gzip.open(p, "rt"))}
    except Exception as e: print("unreadable", p, e)
if "BASE" not in E: sys.exit("no BASE eval")
U = set(E["BASE"]).intersection(*[set(v) for v in E.values()])
def macro(rs):
    t = {}
    for u in U: t.setdefault(rs[u]["task"], []).append(rs[u]["ans"] == rs[u]["gold"])
    return 100 * sum(sum(v) / len(v) for v in t.values()) / len(t)
print(f"items in all arms: {len(U)}")
M = {}
btok = sum(E["BASE"][u]["ntok"] for u in U) / len(U)
for k, rs in E.items():
    M[k] = macro(rs); unp = sum(rs[u]["ans"] is None for u in U) / len(U); tok = sum(rs[u]["ntok"] for u in U) / len(U)
    cap = sum(rs[u]["ntok"] >= 1024 for u in U)
    print(f"{k:6s} macro {M[k]:.2f}  unparsed {100*unp:.1f}%  tok/q {tok:.0f} ({tok/btok:.2f}x BASE)  cap {cap}"
          f"  validity unp<=10% {'ok' if unp <= .10 else 'FLAG'} tok<=1.5x {'ok' if tok <= 1.5 * btok else 'FLAG'}")
def arm(a):
    s = [M[k] for k in (a + "1", a + "2") if k in M]
    return sum(s) / len(s) if s else float("nan"), len(s)
A = {a: arm(a) for a in ("THK", "OWN", "S2D")}
for a, (m, n) in A.items(): print(f"{a}: mean {m:.2f} over {n} seed(s), vs BASE {m - M['BASE']:+.2f}")
def verdict(name, d, bar): print(f"{name}: {d:+.2f} (bar {bar:+.1f}) -> {'PASS' if d >= bar else 'FAIL'}")
verdict("P1 THK-BASE", A["THK"][0] - M["BASE"], 3.0)
verdict("P2 THK-OWN", A["THK"][0] - A["OWN"][0], 1.5)
verdict("P3 S2D-BASE", A["S2D"][0] - M["BASE"], 3.0)
def paired(a, b):
    f = bb = 0
    for s in "12":
        if a + s not in E: continue
        for u in U:
            x = E[a + s][u]["ans"] == E[a + s][u]["gold"]
            y = (E[b + s] if b + s in E else E[b])[u]; y = y["ans"] == y["gold"]
            f += x and not y; bb += y and not x
    print(f"paired {a} vs {b} (pooled seeds): fixed {f} broken {bb} sign p={sign_p(f, bb):.4f}")
paired("THK", "OWN"); paired("THK", "BASE"); paired("OWN", "BASE"); paired("S2D", "BASE")
print("\nper-task (BASE, THK mean, OWN mean, S2D mean):")
tasks = sorted({E["BASE"][u]["task"] for u in U})
for t in tasks:
    uu = [u for u in U if E["BASE"][u]["task"] == t]
    acc = lambda k: 100 * sum(E[k][u]["ans"] == E[k][u]["gold"] for u in uu) / len(uu)
    row = [acc("BASE")] + [sum(acc(a + s) for s in "12" if a + s in E) / max(1, sum(a + s in E for s in "12")) for a in ("THK", "OWN", "S2D")]
    print(f"  {t[:34]:34s} " + " ".join(f"{x:5.1f}" for x in row))
print("\ntraining data / logs:")
for p in sorted(glob.glob(os.path.join(D, "examples_*.json"))) + sorted(glob.glob(os.path.join(D, "train_log_*.json"))):
    try: print(" ", os.path.basename(p), json.dumps(json.load(open(p)))[:400])
    except Exception as e: print("  unreadable", p, e)
