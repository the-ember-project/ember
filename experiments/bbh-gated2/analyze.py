"""Analyse bbh-gated2: python analyze.py [outdir]. Held-out greedy PAL (strict parser, as saved). Seed-level comparisons."""
import json, math, os, statistics as S, sys
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output")
IN = ["tracking_shuffled_objects_five_objects", "tracking_shuffled_objects_seven_objects", "object_counting",
      "reasoning_about_colored_objects", "boolean_expressions", "multistep_arithmetic_two"]
OUT = ["navigate", "web_of_lies", "logical_deduction_three_objects", "date_understanding", "temporal_sequences", "penguins_in_a_table"]
TRK, NONTRK, WOL, OUTX = IN[:2], IN[2:], ["web_of_lies"], [t for t in OUT if t != "web_of_lies"]
def sign_p(f, b):
    n = f + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(f, b) + 1)) / 2 ** n)
def load(arm):
    p = os.path.join(D, f"eval_{arm}.jsonl")
    return {r["uid"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else None
ok = lambda r: r["pal"] == r["gold"]
acc = lambda R, s: 100 * sum(ok(R[u]) for u in s) / max(1, len(s))
cap = lambda R, s: 100 * sum(R[u]["ntok"] >= 510 for u in s) / max(1, len(s))
B = load("BASE")
A = {a: load(a) for a in ("G1", "G2", "G3", "W1", "W2", "W3") if load(a)}
GS = os.path.join(D, "gen_stats.json")
if os.path.exists(GS):
    st = json.load(open(GS)); print("gen stats (train half): " + "; ".join(f"{t[:14]} cov {v['label_cov']:.2f} prec {v['label_prec']:.2f} greedy {v['pal_greedy']:.2f}" for t, v in st.items()))
for a in A:
    p = os.path.join(D, f"train_log_{a}.json")
    if os.path.exists(p): L = json.load(open(p)); print(f"{a}: pairs {L['stats'].get('pairs')} steps {L['steps']} last (dpo,nll,acc,margin) {L['last']}")
sel = lambda tasks: [u for u, r in B.items() if r["task"] in tasks]
print("\n| task | n | BASE | " + " | ".join(A) + " |")
for t in IN + OUT:
    s = sel([t])
    if s: print(f"| {t[:28]} | {len(s)} | {acc(B, s):.1f} | " + " | ".join(f"{acc(A[a], s):.1f}" for a in A) + " |")
gain = {}
for gname, tasks in {"IN": IN, "TRACK": TRK, "NONTRACK": NONTRK, "WOL": WOL, "OUT_x_wol": OUTX, "OUT": OUT}.items():
    s = sel(tasks); print(f"\n## {gname} n={len(s)}: BASE {acc(B, s):.1f} (cap {cap(B, s):.1f}%)")
    for a, R in A.items():
        fx = sum(ok(R[u]) and not ok(B[u]) for u in s); br = sum(ok(B[u]) and not ok(R[u]) for u in s); d = acc(R, s) - acc(B, s)
        gain[(gname, a)] = d
        print(f"  {a} {acc(R, s):.1f} Δ {d:+.1f} ({fx}/{br}, p={sign_p(fx, br):.3g}) cap {cap(R, s):.1f}%{' FLAG cap' if cap(R, s) > cap(B, s) + 5 else ''}")
def arm(g, p): return [gain[(g, a)] for a in A if a.startswith(p)]
def welch(x, y):
    if len(x) < 2 or len(y) < 2: return float("nan")
    se = math.sqrt(S.variance(x) / len(x) + S.variance(y) / len(y)); return (S.mean(x) - S.mean(y)) / se if se else float("inf")
H = {}
g, w = arm("TRACK", "G"), arm("TRACK", "W")
if g and w:
    print(f"\nTRACK seed gains G {g} W {w}: W−G {S.mean(w) - S.mean(g):+.1f} (Welch t {welch(w, g):.2f})")
    H["H1"] = S.mean(w) - S.mean(g) >= 8 and min(w) > S.mean(g)
    gn, wn = arm("NONTRACK", "G"), arm("NONTRACK", "W")
    print(f"NONTRACK seed gains G {gn} W {wn}: W−G {S.mean(wn) - S.mean(gn):+.1f}"); H["H2"] = S.mean(wn) - S.mean(gn) >= -2
allw = arm("WOL", "")
if allw:
    print(f"WOL seed gains (all 6) {allw}: mean {S.mean(allw):+.1f}, >0 in {sum(x > 0 for x in allw)}/{len(allw)}")
    H["H3"] = S.mean(allw) >= 6 and sum(x > 0 for x in allw) >= 4
    ox = arm("OUT_x_wol", ""); print(f"OUT excl. wol seed gains {ox}: mean {S.mean(ox):+.1f}"); H["H4"] = S.mean(ox) >= -2
    gi = arm("IN", "G"); print(f"IN G-arm seed gains {gi}: mean {S.mean(gi):+.1f} (bbh-gated: +8.7, +17.1)")
print("\nVERDICTS:", {k: "PASS" if x else "FAIL" for k, x in H.items()})
