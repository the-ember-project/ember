"""rg-labelablate analysis (pre-registered in README #104). Usage: python analyze.py [new_outdir]
Old arms from rg-recipe (same eval items, QHASH 7735cf22f6): BASE sPg, LF1, LF2, VER. New: LFC1, LFC2, VER2."""
import gzip, json, os, sys
from math import comb
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "../rg-recipe")
NEW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, "gpu-output", "out")
SRC = {"sPg": f"{R}/gpu-output/out", "LF2": f"{R}/gpu-output/out", "LF1": f"{R}/run1-output/out", "VER": f"{R}/run1-output/out",
       "LFC1": NEW, "LFC2": NEW, "VER2": NEW}
L = {}
for k, d in SRC.items():
    p = os.path.join(d, f"eval_{k}.jsonl.gz")
    if os.path.exists(p): L[k] = {r["uid"]: r for r in map(json.loads, gzip.open(p, "rt"))}
    else: print("MISSING", k)
E = [u for u, r in L["sPg"].items() if r["split"] == "eval"]
TASKS = list(dict.fromkeys(L["sPg"][u]["task"] for u in E))
C = {k: {u: bool(v[u]["ok"][0]) for u in E} for k, v in L.items() if all(u in v for u in E)}
def macro(k): return 100 * sum(sum(C[k][u] for u in E if L["sPg"][u]["task"] == t) / sum(L["sPg"][u]["task"] == t for u in E) for t in TASKS) / len(TASKS)
def unp(k): return 100 * sum(L[k][u]["ans"][0] is None for u in E) / len(E)
def sign_p(f, b):
    n = f + b; return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(f, b) + 1)) / 2 ** n)
def mean(ks): ks = [k for k in ks if k in C]; return (sum(macro(k) for k in ks) / len(ks), ks) if ks else (float("nan"), ks)
O = []
O.append("task            " + " ".join(f"{k:>5s}" for k in C))
for t in TASKS:
    U = [u for u in E if L["sPg"][u]["task"] == t]
    O.append(f"{t[:15]:15s} " + " ".join(f"{100*sum(C[k][u] for u in U)/len(U):5.0f}" for k in C))
O.append("MACRO " + " ".join(f"{k} {macro(k):.1f}" for k in C))
O.append("unparsed % " + " ".join(f"{k} {unp(k):.1f}" for k in C))
for k in C:
    if k == "sPg": continue
    f = sum(C[k][u] and not C["sPg"][u] for u in E); b = sum(C["sPg"][u] and not C[k][u] for u in E)
    O.append(f"  {k} vs BASE: {macro(k)-macro('sPg'):+.1f} fixed {f} broken {b} sign p={sign_p(f, b):.4f} (descriptive)")
lf, _ = mean(["LF1", "LF2"]); lfc, kc = mean(["LFC1", "LFC2"]); ver, kv = mean(["VER", "VER2"])
O.append(f"P1 LFC mean {lfc:.1f} ({kc}) - LF mean {lf:.1f} = {lfc-lf:+.1f} (bar >= +3, each LFC seed > LF mean: "
         f"{[round(macro(k)-lf,1) for k in kc]}) -> {'PASS' if lfc-lf >= 3 and all(macro(k) > lf for k in kc) else 'FAIL'}")
O.append(f"P2 VER mean {ver:.1f} ({kv}) - LFC mean {lfc:.1f} = {ver-lfc:+.1f} (bar >= +3) -> {'PASS' if ver-lfc >= 3 else 'FAIL'}")
if "VER2" in C: O.append(f"P3 VER2 - BASE = {macro('VER2')-macro('sPg'):+.1f} (bar >= +5) -> {'PASS' if macro('VER2')-macro('sPg') >= 5 else 'FAIL'}")
for n in ("LFC1", "LFC2", "VER2"):
    p = os.path.join(NEW, f"train_log_{n}.json")
    if os.path.exists(p):
        g = json.load(open(p)); O.append(f"train_log_{n}: pairs {g.get('total')} chosen_correct {g['stats'].get('chosen_correct_frac')} steps {g.get('steps')} last {g.get('hist', [None])[-1] if g.get('hist') else g.get('last')}")
txt = "\n".join(O); print(txt)
if len(sys.argv) == 1: open(os.path.join(H, "results.txt"), "w").write(txt + "\n")
