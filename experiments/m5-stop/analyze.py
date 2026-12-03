"""m5-stop analysis: python experiments/m5-stop/analyze.py [gpu-output dir]"""
import gzip, json, math, os, sys
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output")
CAP = 1377
def sp(f, b):
    n, k = f + b, min(f, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
def load(p):
    if not os.path.exists(p): return None
    op = gzip.open if p.endswith(".gz") else open
    return {r["idx"]: r for r in map(json.loads, op(p, "rt"))}
def cmp(x, y):
    ks = sorted(set(x) & set(y)); f = sum(x[k] and not y[k] for k in ks); b = sum(y[k] and not x[k] for k in ks)
    return round(100 * (sum(x[k] for k in ks) - sum(y[k] for k in ks)) / len(ks), 2), f, b, sp(f, b)
pct = lambda d: None if not d else round(100 * sum(d.values()) / len(d), 2)
picks = json.load(open(os.path.join(D, "picks.json")))
for k, v in picks.items(): print("PICK", k, v["pick"], {a: round(s, 4) for a, s in v["scores"].items()})
for nm in ("S1", "S2"):
    p = os.path.join(D, f"train_log_{nm}.json")
    if os.path.exists(p):
        for k, v in json.load(open(p)).items(): print("train", nm, "n", v["n"], "steps", v["steps"], "ckpt margins", v["ckpt_margin"])
P1, P2 = picks.get("S1", {}).get("pick"), picks.get("S2", {}).get("pick")
arms = [x for x in [P1, P2, "SOUP", "BASE"] if x]
cot = {a: load(os.path.join(D, f"test_eval_{a}.jsonl")) for a in arms}
mixr = {a: load(os.path.join(D, f"test_mix_{a}.jsonl.gz")) for a in arms}
ms = json.load(open(os.path.join(D, "test_mix_summary.json"))) if os.path.exists(os.path.join(D, "test_mix_summary.json")) else {}
C = {a: (None if not cot[a] else {k: bool(r["correct"]) for k, r in cot[a].items()}) for a in arms}
M = {a: (None if not mixr[a] else {k: bool(r["correct"]) for k, r in mixr[a].items()}) for a in arms}
MC = {a: (None if not mixr[a] else {k: bool(r["correct_c"]) for k, r in mixr[a].items()}) for a in arms}
hits = {a: (None if not cot[a] else sum(r["ntok"] >= 510 for r in cot[a].values())) for a in arms}
for a in arms:
    print(f"{a:8s} cot {pct(C[a])} hits {hits[a]} | mix7 {pct(M[a])} ({ms.get(a, {}).get('mix7_tok_per_q')} tok) | "
          f"mix7c {pct(MC[a])} ({ms.get(a, {}).get('mix7c_tok_per_q')} tok) | pal_exec {ms.get(a, {}).get('pal_exec_rate')}")
def crit(name, x, y, thr, needp):
    if x is None or y is None: print(name, "missing"); return None
    d, f_, b, p = cmp(x, y); ok = d >= thr and (p < .05 if needp else True)
    print(f"{name}: {d:+.2f} ({f_}/{b}, p={p:.3g}) thr {thr:+} -> {'PASS' if ok else 'FAIL'}"); return d, ok
if C.get("BASE"): print("V BASE cot 68-72:", 68 <= pct(C["BASE"]) <= 72, "| mix7 PAL exec >= .85:", {a: ms.get(a, {}).get("pal_exec_rate") for a in arms})
seeds = [x for x in (P1, P2) if x and x != "BASE"]
p1 = [pct(M[s]) >= 83.2 and (ms.get(s, {}).get("mix7_tok_per_q") or 1e9) <= CAP for s in seeds if M.get(s)]
print("P1 (M5) both seeds mix7 >= 83.2 at <= 1377 tok:", len(p1) == 2 and all(p1), {s: pct(M[s]) for s in seeds})
r2 = [crit(f"P2 mix7 {s}-BASE", M.get(s), M.get("BASE"), 4.0, True) for s in seeds]
print("P2:", len(r2) == 2 and all(x and x[1] for x in r2))
r3 = [crit(f"P3 mix7c-mix7 {s}", MC.get(s), M.get(s), 0.0, False) for s in seeds]
if len(r3) == 2 and all(r3): print("P3:", sum(x[0] for x in r3) / 2 >= 1.0 and all(x[0] >= 0 for x in r3), "mean", sum(x[0] for x in r3) / 2)
if M.get("SOUP") and seeds:
    best = max(pct(M[s]) for s in seeds); print("P4 SOUP mix7", pct(M["SOUP"]), ">= best-0.5", best - 0.5, "->", pct(M["SOUP"]) >= best - 0.5)
    for s in seeds: crit(f"expl mix7 SOUP-{s}", M["SOUP"], M[s], 0, False)
r5 = [crit(f"P5 cot {s}-BASE", C.get(s), C.get("BASE"), 3.0, True) for s in seeds]
print("P5:", len(r5) == 2 and all(x and x[1] for x in r5) and all((hits[s] or 0) <= 60 for s in seeds), {s: hits[s] for s in seeds})
crit("expl mix7c SOUP-BASE mix7", MC.get("SOUP"), M.get("BASE"), 0, False)
# --- Addendum #59: L2 'intended answer' scoring (experiments/scorer-audit), secondary reporting only ---
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scorer-audit"))
try:
    from collections import Counter
    import lenient2
    def _ok(v, g):
        try: return v is not None and abs(float(v) - float(g)) < 1e-6
        except Exception: return False
    def _vote(xs):
        xs = [x for x in xs if x is not None]
        return Counter(xs).most_common(1)[0][0] if xs else None
    G = {k: r["gold"] for k, r in (mixr.get("BASE") or {}).items()}
    CL = {a: (None if not cot[a] else {k: _ok(lenient2.l2(r["tail"]), G.get(k)) for k, r in cot[a].items()}) for a in arms}
    ML = {a: (None if not mixr[a] else {k: _ok(_vote([lenient2.l2(t) for t in r["cot_tails"][:2]] + list(r["pal"])), r["gold"])
                                         for k, r in mixr[a].items()}) for a in arms}
    for a in arms: print(f"L2 {a:8s} cot {pct(CL[a])} | mix7 {pct(ML[a])}")
    for s in seeds: crit(f"L2 cot {s}-BASE", CL.get(s), CL.get("BASE"), 0, False); crit(f"L2 mix7 {s}-BASE", ML.get(s), ML.get("BASE"), 0, False)
    print("M5 under L2 (both seeds mix7 >= 83.67):", all(ML.get(s) and pct(ML[s]) >= 83.67 for s in seeds) and len(seeds) == 2)
except Exception as e:
    print("L2 section failed:", repr(e))
