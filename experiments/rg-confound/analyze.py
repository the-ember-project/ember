"""rg-confound analysis (pre-registered in README #106). Derived from rg-labelablate analysis. Usage: python analyze.py [new_outdir]
Old arms from rg-recipe (same eval items, QHASH 7735cf22f6): BASE sPg, LF1, LF2, VER. New: LFC1, LFC2, VER2."""
import gzip, json, os, sys
from math import comb
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "../rg-recipe"); LA = os.path.join(H, "../rg-labelablate/gpu-output/out")
NEW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, "gpu-output", "out")
SRC = {"sPg": f"{R}/gpu-output/out", "LF2": f"{R}/gpu-output/out", "LF1": f"{R}/run1-output/out", "VER": f"{R}/run1-output/out",
       "LFC1": LA, "LFC2": LA, "VER2": LA, "VER372a": NEW, "VER372b": NEW, "LF372a": NEW, "LF372b": NEW}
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
lfc, kc = mean(["LFC1", "LFC2"]); ver, kv = mean(["VER", "VER2"]); v3, k3 = mean(["VER372a", "VER372b"]); l3, kl = mean(["LF372a", "LF372b"])
O.append(f"C1 VER372 mean {v3:.1f} ({k3}) - LFC mean {lfc:.1f} = {v3-lfc:+.1f} (bar >= +3) -> {'PASS' if len(k3)==2 and v3-lfc >= 3 else 'FAIL'}")
O.append(f"C2 VER(644) mean {ver:.1f} - VER372 mean {v3:.1f} = {ver-v3:+.1f} (bar >= +2) -> {'PASS' if len(k3)==2 and ver-v3 >= 2 else 'FAIL'}")
O.append(f"C3 LFC mean {lfc:.1f} - LF372 mean {l3:.1f} ({kl}) = {lfc-l3:+.1f} (bar >= +2) -> {'PASS' if len(kl)==2 and lfc-l3 >= 2 else 'FAIL'}")
O.append("per-seed: " + " ".join(f"{k} {macro(k):.1f}" for k in k3 + kl))
for n in ("VER372a", "VER372b", "LF372a", "LF372b"):
    p = os.path.join(NEW, f"train_log_{n}.json")
    if os.path.exists(p):
        g = json.load(open(p)); O.append(f"train_log_{n}: steps {g.get('steps')} chosen_correct {g['stats'].get('chosen_correct_frac')} last {g.get('last')}")
txt = "\n".join(O); print(txt)
if len(sys.argv) == 1: open(os.path.join(H, "results.txt"), "w").write(txt + "\n")
