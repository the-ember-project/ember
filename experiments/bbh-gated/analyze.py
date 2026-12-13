"""Analyse bbh-gated: python analyze.py [outdir]. Held-out greedy PAL (strict parser, as saved)."""
import json, math, os, sys
from collections import Counter
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output")
IN = ["tracking_shuffled_objects_five_objects", "tracking_shuffled_objects_seven_objects", "object_counting",
      "reasoning_about_colored_objects", "boolean_expressions", "multistep_arithmetic_two"]
OUT = ["navigate", "web_of_lies", "logical_deduction_three_objects", "date_understanding", "temporal_sequences", "penguins_in_a_table"]
REF = dict(zip(IN, [43.2, 68.0, 12.8, 6.0, 8.8, 6.4]))   # single-task held-out gains from earlier experiments
def sign_p(f, b):
    n = f + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(f, b) + 1)) / 2 ** n)
def load(arm):
    p = os.path.join(D, f"eval_{arm}.jsonl")
    return {r["uid"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else None
ok = lambda r: r["pal"] == r["gold"]
acc = lambda R, s: 100 * sum(ok(R[u]) for u in s) / max(1, len(s))
unm = lambda R, s: 100 * sum(R[u]["pal"] is None for u in s) / max(1, len(s))
cap = lambda R, s: 100 * sum(R[u]["ntok"] >= 510 for u in s) / max(1, len(s))
B = load("BASE"); V = load("VOTE") or {}
for r in V.values():
    c = Counter(x for x in r["pals"] if x); r["pal"] = c.most_common(1)[0][0] if c else None
    r["ntok"] = max(r["ntok"]) if r["ntok"] else 0
G = {a: load(a) for a in ("G1", "G2") if load(a)}
GS = os.path.join(D, "gen_stats.json")
if os.path.exists(GS):
    st = json.load(open(GS)); print("gen stats (train half): " + "; ".join(f"{t[:14]} cov {v['label_cov']:.2f} prec {v['label_prec']:.2f} greedy {v['pal_greedy']:.2f}" for t, v in st.items()))
for a in G:
    p = os.path.join(D, f"train_log_{a}.json")
    if os.path.exists(p): L = json.load(open(p)); print(f"{a}: pairs {L['stats'].get('pairs')} steps {L['steps']} last (dpo,nll,acc,margin) {L['last']}")
sel = lambda tasks: [u for u, r in B.items() if r["task"] in tasks]
print("\n| task | n | BASE | VOTE | " + " | ".join(G) + " | mean G−BASE | single-task ref |")
for t in IN + OUT:
    s = sel([t])
    if not s: continue
    vs = [u for u in s if u in V]
    gm = sum(acc(G[a], s) for a in G) / max(1, len(G))
    print(f"| {t[:28]} | {len(s)} | {acc(B, s):.1f} | {acc(V, vs) if vs else float('nan'):.1f} | " + " | ".join(f"{acc(G[a], s):.1f}" for a in G)
          + f" | {gm - acc(B, s):+.1f} | {REF.get(t, '-')} |")
H = {}
groups = {"IN": IN, "IN_nontrack": IN[2:], "OUT": OUT}
for gname, tasks in groups.items():
    s = sel(tasks)
    print(f"\n## {gname} n={len(s)}: BASE {acc(B, s):.1f} (unm {unm(B, s):.1f}% cap {cap(B, s):.1f}%)" + (f" VOTE {acc(V, [u for u in s if u in V]):.1f}" if gname != "OUT" else ""))
    for a, R in G.items():
        fx = sum(ok(R[u]) and not ok(B[u]) for u in s); br = sum(ok(B[u]) and not ok(R[u]) for u in s); d = acc(R, s) - acc(B, s); p = sign_p(fx, br)
        flag = cap(R, s) > cap(B, s) + 5
        print(f"  {a} {acc(R, s):.1f} Δ {d:+.1f} ({fx}/{br}, p={p:.3g}) unm {unm(R, s):.1f}% cap {cap(R, s):.1f}%{' FLAG cap' if flag else ''}")
        if gname == "IN": H[f"H1_{a}"] = d >= 18.0 and p < .05
        if gname == "IN_nontrack": H[f"H2_{a}"] = d >= 5.0 and p < .05
        if gname == "OUT": H[f"H3_{a}"] = d >= -2.0
    if gname == "IN_nontrack" and G:
        gm = sum(acc(G[a], s) for a in G) / len(G); vv = acc(V, [u for u in s if u in V])
        print(f"  mean G {gm:.1f} − VOTE {vv:.1f} = {gm - vv:+.1f}"); H["H4"] = abs(gm - vv) <= 4
print("\nVERDICTS:", {k: "PASS" if x else "FAIL" for k, x in H.items()})
