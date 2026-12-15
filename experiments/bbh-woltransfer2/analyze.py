"""Analyse bbh-woltransfer2 (X = 6-task mixture minus tracking, T = tracking only): python analyze.py [outdir]. Held-out greedy PAL (strict parser, as saved). Seed-level comparisons."""
import json, math, os, statistics as S, sys
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output")
IN = ["tracking_shuffled_objects_five_objects", "tracking_shuffled_objects_seven_objects", "object_counting",
      "reasoning_about_colored_objects", "boolean_expressions", "multistep_arithmetic_two"]
OUT = ["web_of_lies", "navigate"]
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
A = {a: load(a) for a in ("X1", "X2", "X3", "T1", "T2", "T3") if load(a)}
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

def g(arm, t):
    s = sel([t]); return acc(A[arm], s) - acc(B, s)
print()
for t in IN + OUT:
    s = sel([t])
    for a in A:
        f = sum(ok(A[a][u]) and not ok(B[u]) for u in s); b = sum(ok(B[u]) and not ok(A[a][u]) for u in s)
        print(f"{t[:20]} {a}: {g(a, t):+.1f} ({f}/{b}, p={sign_p(f, b):.3g}) cap {cap(A[a], s):.1f}% (BASE {cap(B, s):.1f}%) answered {sum(A[a][u]['pal'] is not None for u in s)}/{len(s)}")
Bs = [a for a in A if a[0] == "X"]; Cs = [a for a in A if a[0] == "T"]
m = lambda xs: S.mean(xs) if xs else float("nan")
H = {}
vb = m([g(a, "object_counting") for a in Bs]); vc = m([(g(a, "tracking_shuffled_objects_five_objects") + g(a, "tracking_shuffled_objects_seven_objects")) / 2 for a in Cs])
print(f"\nValidity: X on counting {vb:+.1f} (>=+5: {vb >= 5}); T on tracking 5/7 mean {vc:+.1f} (>=+15: {vc >= 15})")
bw = [g(a, "web_of_lies") for a in Bs]; cw = [g(a, "web_of_lies") for a in Cs]
print(f"wol gains X {[round(x, 1) for x in bw]} mean {m(bw):+.1f}; T {[round(x, 1) for x in cw]} mean {m(cw):+.1f}")
H["H1"] = "PASS" if (m(bw) >= 6 and sum(x > 0 for x in bw) >= 2) else "FAIL"
H["H2"] = "PASS" if (m(cw) >= 6 and sum(x > 0 for x in cw) >= 2) else "FAIL"
for t in IN + OUT: print(f"{t[:24]}: X mean {m([g(a, t) for a in Bs]):+.1f}, T mean {m([g(a, t) for a in Cs]):+.1f}")
print("\nVERDICTS:", H, "(valid X:", vb >= 5, "valid T:", vc >= 15, ")")
