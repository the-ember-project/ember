"""rg-recipe analysis (pre-registered in README, written #101 before any output). Usage: python analyze.py [outdir]"""
import gzip, json, os, sys
from collections import Counter
from math import comb

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output", "out")
L = {}
for f in os.listdir(OUT):
    if f.startswith("eval_") and f.endswith(".jsonl.gz"):
        L[f[5:-9]] = {r["uid"]: r for r in map(json.loads, gzip.open(os.path.join(OUT, f), "rt"))}
E = [u for u, r in L["sPg"].items() if r["split"] == "eval"]
PR = [u for u, r in L["sPg"].items() if r["split"] == "probe"]
TASKS = list(dict.fromkeys(L["sPg"][u]["task"] for u in E))
def vote(a):
    c = Counter(x for x in a if x); return c.most_common(1)[0][0] if c else None
def ok_vote(r):
    v = vote(r["ans"]); return v is not None and r["ok"][r["ans"].index(v)]
def pair_agree(xs):
    p = [(i, j) for i in range(len(xs)) for j in range(i + 1, len(xs))]
    return sum(xs[i] is not None and xs[i] == xs[j] for i, j in p) / len(p)
def sign_p(f, b):
    n = f + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(f, b) + 1)) / 2 ** n)

# per-item correctness for each method on eval items
C = {}
for k in ["sCg", "sPg", "bCg", "bPg", "LF1", "LF2", "VER"]:
    if k in L: C[k] = {u: bool(L[k][u]["ok"][0]) for u in E}
C["sCs5"] = {u: ok_vote(L["sCs"][u]) for u in E}
lf = [k for k in ("LF1", "LF2") if k in C]
# router (bbh-router rule, probe items only, no labels): agreePAL = LF1/LF2 greedy agree; agreeCoT = mean pairwise CoT agreement
route = {}
for t in TASKS:
    P = [u for u in PR if L["sPg"][u]["task"] == t]
    aP = sum(L["LF1"][u]["ans"][0] is not None and L["LF1"][u]["ans"][0] == L["LF2"][u]["ans"][0] for u in P) / max(1, len(P)) if len(lf) == 2 else 0
    aC = sum(pair_agree(L["sCs"][u]["ans"]) for u in P) / max(1, len(P))
    route[t] = ("PAL" if aP > aC else "CoT", round(aP, 2), round(aC, 2))
for s in lf:
    C["R_" + s] = {u: (C[s][u] if route[L["sPg"][u]["task"]][0] == "PAL" else C["sCs5"][u]) for u in E}
def tacc(k, t):
    U = [u for u in E if L["sPg"][u]["task"] == t]; return 100 * sum(C[k][u] for u in U) / len(U)
def macro(k): return sum(tacc(k, t) for t in TASKS) / len(TASKS)
M = {k: macro(k) for k in C}
o3 = sum(max(tacc("bCg", t), tacc("bPg", t)) for t in TASKS) / len(TASKS)
unp = lambda k: 100 * sum(L[k][u]["ans"][0] is None for u in E) / len(E)
out = [f"eval items {len(E)} ({len(TASKS)} tasks), probe {len(PR)}"]
out.append("task           sCg  sCs5  sPg | LF1  LF2  VER | bCg  bPg | route (aPAL aCoT)")
for t in TASKS:
    out.append(f"{t[:13]:13s} " + " ".join(f"{tacc(k, t):5.1f}" for k in ["sCg", "sCs5", "sPg"]) + " | " +
               " ".join(f"{tacc(k, t):5.1f}" if k in C else "  -  " for k in ["LF1", "LF2", "VER"]) + " | " +
               f"{tacc('bCg', t):5.1f} {tacc('bPg', t):5.1f} | {route[t]}")
out.append("MACRO " + " ".join(f"{k} {v:.1f}" for k, v in M.items()) + f" | 3B oracle-best-fixed {o3:.1f}")
out.append("unparsed % (eval): " + " ".join(f"{k} {unp(k):.1f}" for k in L if k != "sCs"))
lfm = sum(M[s] for s in lf) / max(1, len(lf)); rm = sum(M["R_" + s] for s in lf) / max(1, len(lf))
g = lfm - M["sPg"]
out.append(f"H1 LF mean {lfm:.1f} - BASE PAL {M['sPg']:.1f} = {g:+.1f} (bar +3.0, each seed > 0: {[round(M[s]-M['sPg'],1) for s in lf]}) -> "
           f"{'PASS' if g >= 3 and all(M[s] > M['sPg'] for s in lf) else 'FAIL'}")
for s in lf + (["VER"] if "VER" in C else []):
    f_ = sum(C[s][u] and not C["sPg"][u] for u in E); b_ = sum(C["sPg"][u] and not C[s][u] for u in E)
    out.append(f"  {s} vs BASE PAL: fixed {f_} broken {b_} sign p={sign_p(f_, b_):.4f} (descriptive)")
if "VER" in C:
    vg = M["VER"] - M["sPg"]
    out.append(f"H2a VER - BASE PAL = {vg:+.1f} (bar +5) -> {'PASS' if vg >= 5 else 'FAIL'}")
    out.append(f"H2b LF gain / VER gain = {g / vg if vg > 0 else float('nan'):.2f} (bar >= 0.5) -> {'PASS' if vg > 0 and g / vg >= 0.5 else 'FAIL'}")
else: out.append("H2: VER arm missing (time guard) -> not testable")
out.append(f"H3 router mean {rm:.1f} vs 3B oracle-best-fixed {o3:.1f}: {rm-o3:+.1f} (bar >= 0) -> {'PASS' if rm >= o3 else 'FAIL'}; "
           f"per seed {[round(M['R_'+s]-o3,1) for s in lf]}; vs 3B CoT greedy {rm-M['bCg']:+.1f}")
best = max(lfm, M["sCs5"])
out.append(f"H4 router {rm:.1f} vs max(LF PAL {lfm:.1f}, CoT maj@5 {M['sCs5']:.1f}) + 1 -> {'PASS' if rm >= best + 1 else 'FAIL'} ({rm-best:+.1f})")
tok = lambda k, us: sum(L[k][u]["ntok"][0] if k != "sCs" else sum(L[k][u]["ntok"]) for u in us) / max(1, len(us))
for s in lf:
    rt = sum((L[s][u]["ntok"][0] if route[L["sPg"][u]["task"]][0] == "PAL" else sum(L["sCs"][u]["ntok"])) for u in E) / len(E)
    out.append(f"tokens/item {s} router {rt:.0f} = {rt / tok('bCg', E):.2f}x 3B CoT greedy ({tok('bCg', E):.0f}); LF PAL greedy {tok(s, E):.0f}")
for f in sorted(os.listdir(OUT)):
    if f.startswith("train_log_"):
        d = json.load(open(os.path.join(OUT, f)))
        out.append(f"{f}: pairs {d['stats'].get('pairs')} chosen_correct {d['stats'].get('chosen_correct_frac')} steps {d['steps']} last {d['last']} (margin<25 valid: {d['last'][3] < 25})")
txt = "\n".join(out); print(txt)
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.txt"), "w").write(txt + "\n")
