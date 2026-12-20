"""bbh-precrule analysis: python analyze.py [outdir]. Writes results.txt. Per-task held-out PAL greedy gain (mean of G1/G2) vs
gen-time own-vote label precision (diagnostic, from gold) and agreement (label-free)."""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "gpu-output")
L = lambda a: {r["uid"]: r for r in map(json.loads, open(os.path.join(D, f"eval_{a}.jsonl")))} if os.path.exists(os.path.join(D, f"eval_{a}.jsonl")) else None
B = L("BASE"); A = {a: L(a) for a in ("G1", "G2") if L(a)}
st = json.load(open(os.path.join(D, "gen_stats.json")))
def sign_p(f, b):
    n = f + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(f, b) + 1)) / 2 ** n)
def rank(x):
    o = sorted(range(len(x)), key=lambda i: x[i]); r = [0.0] * len(x); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and x[o[j + 1]] == x[o[i]]: j += 1
        for k in range(i, j + 1): r[o[k]] = (i + j) / 2
        i = j + 1
    return r
def spearman(x, y):
    if len(x) < 3: return float("nan")
    rx, ry = rank(x), rank(y); mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    c = sum((a - mx) * (b - my) for a, b in zip(rx, ry)); v = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return c / v if v else float("nan")
ok = lambda r: r["pal"] == r["gold"]
acc = lambda R, s: 100 * sum(ok(R[u]) for u in s) / max(1, len(s))
unp = lambda R, s: 100 * sum(R[u]["pal"] is None for u in s) / max(1, len(s))
tasks = [t for t in st if any(r["task"] == t for r in B.values())]
out = []
for a in A:
    p = os.path.join(D, f"train_log_{a}.json")
    if os.path.exists(p): T = json.load(open(p)); out.append(f"{a}: pairs {T['stats'].get('pairs')} steps {T['steps']} last (dpo,nll,acc,margin) {T['last']}")
out.append("| task | n | cov | prec | agree | BASE | " + " | ".join(A) + " | gain | gain BASE-parsed | unp B/" + "/".join(A) + " |")
G, Gp = {}, {}
for t in tasks:
    s = [u for u, r in B.items() if r["task"] == t]; sp = [u for u in s if B[u]["pal"] is not None]
    G[t] = sum(acc(R, s) - acc(B, s) for R in A.values()) / len(A)
    Gp[t] = sum(acc(R, sp) - acc(B, sp) for R in A.values()) / len(A) if sp else float("nan")
    v = st[t]
    out.append(f"| {t[:26]} | {len(s)} | {v['label_cov']:.2f} | {v['label_prec']:.2f} | {v['agree']:.2f} | {acc(B, s):.1f} | "
               + " | ".join(f"{acc(R, s):.1f}" for R in A.values()) + f" | {G[t]:+.1f} | {Gp[t]:+.1f} | {unp(B, s):.0f}/" + "/".join(f"{unp(R, s):.0f}" for R in A.values()) + " |")
allu = list(B)
for a, R in A.items():
    fx = sum(ok(R[u]) and not ok(B[u]) for u in allu); br = sum(ok(B[u]) and not ok(R[u]) for u in allu)
    out.append(f"pooled {a}: fixed {fx} broken {br} p={sign_p(fx, br):.3g}")
sig = [t for t in tasks if st[t]["label_cov"] >= 0.10]
meet = [t for t in sig if st[t]["label_prec"] >= 0.8]; fail = [t for t in sig if st[t]["label_prec"] < 0.8]
mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
out.append(f"signal tasks (cov>=.10): {len(sig)}; meet (prec>=.8): {meet}; fail: {fail}; no-signal: {[t for t in tasks if t not in sig]}")
V = {}
if len(meet) >= 2 and len(fail) >= 2:
    d = mean([G[t] for t in meet]) - mean([G[t] for t in fail]); V["H1"] = "PASS" if d >= 5 else "FAIL"
    dp = mean([Gp[t] for t in meet]) - mean([Gp[t] for t in fail])
    out.append(f"H1 meet {mean([G[t] for t in meet]):+.1f} - fail {mean([G[t] for t in fail]):+.1f} = {d:+.1f} (>= +5): {V['H1']}  | H1b on BASE-parsed items: {dp:+.1f}")
else: V["H1"] = "NOT TESTABLE"; out.append(f"H1 not testable: meet {len(meet)}, fail {len(fail)} (need >=2 each)")
r2 = spearman([st[t]["label_prec"] for t in sig], [G[t] for t in sig]); V["H2"] = "PASS" if r2 >= 0.3 else "FAIL"
out.append(f"H2 Spearman(prec, gain) over {len(sig)} signal tasks = {r2:+.2f} (>= +0.30): {V['H2']}")
m = mean([G[t] for t in tasks]); V["H3"] = "PASS" if m >= 0 else "FAIL"
out.append(f"H3 16-task macro gain = {m:+.1f} (>= 0): {V['H3']}  [seeds " + "/".join(f"{mean([acc(R, [u for u in B if B[u]['task'] == t]) - acc(B, [u for u in B if B[u]['task'] == t]) for t in tasks]):+.1f}" for R in A.values()) + "]")
r4 = spearman([st[t]["agree"] for t in tasks], [G[t] for t in tasks]); V["H4"] = "PASS" if r4 >= 0.3 else "FAIL"
out.append(f"H4 Spearman(agreement, gain) over all {len(tasks)} tasks = {r4:+.2f} (>= +0.30): {V['H4']}")
bu = unp(B, allu); out.append(f"validity: BASE unparsed {bu:.1f}% (<=45 else gains reported as parse-dominated); train pairs per arm >= 300: " + str({a: json.load(open(os.path.join(D, f'train_log_{a}.json')))['stats'].get('pairs') for a in A}))
out.append("VERDICTS: " + json.dumps(V))
print("\n".join(out))
if len(sys.argv) == 1: open(os.path.join(HERE, "results.txt"), "w").write("\n".join(out) + "\n")
