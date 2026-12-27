"""rg-lfscale analysis (pre-registered in README #107). Derived from rg-confound analysis. Usage: python analyze.py [new_outdir]
Old arms from rg-recipe (same eval items, QHASH 7735cf22f6): BASE sPg, LF1, LF2, VER. New: LFC1, LFC2, VER2."""
import gzip, json, os, sys
from math import comb
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "../rg-recipe"); LA = os.path.join(H, "../rg-labelablate/gpu-output/out")
NEW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, "gpu-output", "out")
SRC = {"sPg": f"{R}/gpu-output/out", "LF2": f"{R}/gpu-output/out", "LF1": f"{R}/run1-output/out", "VER": f"{R}/run1-output/out",
       "LFC1": LA, "LFC2": LA, "VER2": LA, "LFbigA": NEW, "LFbigB": NEW, "VERbig": NEW}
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
lf, kf = mean(["LF1", "LF2"]); ver, kv = mean(["VER", "VER2"]); big, kb = mean(["LFbigA", "LFbigB"])
ok2 = len(kb) == 2
s1 = ok2 and big - lf >= 3 and all(macro(k) > lf for k in kb)
O.append(f"S1 LFbig mean {big:.2f} ({kb}) - LF mean {lf:.2f} = {big-lf:+.2f} (bar >= +3 and each seed > LF mean) -> {'PASS' if s1 else 'FAIL'}")
O.append(f"S2 LFbig mean {big:.2f} - (VER mean {ver:.2f} - 2) = {big-ver+2:+.2f} (bar >= 0) -> {'PASS' if ok2 and big >= ver - 2 else 'FAIL'}")
O.append("per-seed: " + " ".join(f"{k} {macro(k):.1f}" for k in kb + kf + kv))
if "VERbig" in C: O.append(f"expl: VERbig {macro('VERbig'):.1f} vs VER mean {ver:.2f} = {macro('VERbig')-ver:+.1f}")
for n in ("LFbigA", "LFbigB", "VERbig"):
    p = os.path.join(NEW, f"train_log_{n}.json")
    if os.path.exists(p):
        g = json.load(open(p)); st = g["stats"]
        O.append(f"train_log_{n}: pairs {st.get('pairs')} steps {g.get('steps')} chosen_correct {st.get('chosen_correct_frac')} last [dpo,nll,acc,margin] {g.get('last')}")
txt = "\n".join(O); print(txt)
if len(sys.argv) == 1: open(os.path.join(H, "results.txt"), "w").write(txt + "\n")
