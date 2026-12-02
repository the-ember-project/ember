"""m3-dual analysis: python experiments/m3-dual/analyze.py [gpu-output dir]"""
import gzip, json, math, os, sys
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output")
def sp(f, b):
    n, k = f + b, min(f, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
def load(p):
    if not os.path.exists(p): return None
    op = gzip.open if p.endswith(".gz") else open
    return {r["idx"]: r for r in map(json.loads, op(p, "rt"))}
def cmp(x, y):  # x, y: idx -> bool
    ks = sorted(set(x) & set(y)); f = sum(x[k] and not y[k] for k in ks); b = sum(y[k] and not x[k] for k in ks)
    return round(100 * (sum(x[k] for k in ks) - sum(y[k] for k in ks)) / len(ks), 2), f, b, sp(f, b)
picks = json.load(open(os.path.join(D, "picks.json")))
for k, v in picks.items(): print("PICK", k, v["pick"], {a: round(s, 4) for a, s in v["scores"].items()})
for nm in ("C", "D"):
    p = os.path.join(D, f"train_log_{nm}.json")
    if os.path.exists(p):
        for k, v in json.load(open(p)).items(): print("train", k, "n", v["n"], "steps", v["steps"], "ckpt margins", v["ckpt_margin"])
    p = os.path.join(D, f"train_stats_{nm}.json")
    if os.path.exists(p): s = json.load(open(p)); print("stats", nm, "MIXR", {k: s["MIXR"].get(k) for k in ("pairs", "label_precision_on_pair_q")}, "PAL", s.get("PAL"))
arms = [x for x in [picks.get("D", {}).get("pick"), picks.get("C", {}).get("pick"), "BASE"] if x]
cot = {a: load(os.path.join(D, f"test_eval_{a}.jsonl")) for a in arms}
mix = {a: load(os.path.join(D, f"test_mix_{a}.jsonl.gz")) for a in arms}
pal = {a: load(os.path.join(D, f"testp_eval_{a}.jsonl")) for a in arms}
ms = json.load(open(os.path.join(D, "test_mix_summary.json"))) if os.path.exists(os.path.join(D, "test_mix_summary.json")) else {}
acc = lambda d: None if not d else {k: bool(r["correct"]) for k, r in d.items()}
for a in arms:
    c, m, p = acc(cot[a]), acc(mix[a]), acc(pal[a])
    hits = sum(r["ntok"] >= 510 for r in cot[a].values()) if cot[a] else None
    parsed = 100 * sum(r["pred"] is not None for r in cot[a].values()) / len(cot[a]) if cot[a] else None
    pe = 100 * sum(r["pred"] is not None for r in pal[a].values()) / len(pal[a]) if pal[a] else None
    f = lambda d: None if not d else round(100 * sum(d.values()) / len(d), 2)
    print(f"{a:8s} cot {f(c)} (hits {hits}, parsed {parsed}) | mix7 {f(m)} {ms.get(a, {})} | pal_greedy {f(p)} (exec {pe})")
pd, pc = picks.get("D", {}).get("pick"), picks.get("C", {}).get("pick")
def crit(name, x, y, thr, kind):
    if x is None or y is None: print(name, "missing"); return
    d, f_, b, p = cmp(x, y); ok = d >= thr and (p < .05 if kind == "p" else True)
    print(f"{name}: {d:+.2f} ({f_}/{b}, p={p:.3g}) threshold {thr:+} -> {'PASS' if ok else 'FAIL'}")
if cot.get("BASE"): print("V BASE cot in 68-72:", 68 <= 100 * sum(acc(cot["BASE"]).values()) / len(cot["BASE"]) <= 72)
for a in arms:
    if a in ms: print("V mix7 PAL exec >= .85", a, ms[a].get("pal_exec_rate"))
crit("D1 PAL greedy Dp-BASE", acc(pal.get(pd)), acc(pal.get("BASE")), 4, "p")
crit("D2 mix7 Dp-Cp", acc(mix.get(pd)), acc(mix.get(pc)), 1.5, "")
crit("D3 cot Dp-Cp", acc(cot.get(pd)), acc(cot.get(pc)), -1.0, "")
if cot.get(pd): print("D4 Dp cap hits <= 60:", sum(r["ntok"] >= 510 for r in cot[pd].values()))
if mix.get(pd): print("D5 mix7(Dp) >= 83.2:", round(100 * sum(acc(mix[pd]).values()) / len(mix[pd]), 2))
crit("expl PAL greedy Cp-BASE", acc(pal.get(pc)), acc(pal.get("BASE")), 0, "")
crit("expl mix7 Dp-BASE", acc(mix.get(pd)), acc(mix.get("BASE")), 0, "")
crit("expl mix7 Cp-BASE", acc(mix.get(pc)), acc(mix.get("BASE")), 0, "")
crit("expl cot Dp-BASE", acc(cot.get(pd)), acc(cot.get("BASE")), 0, "")
