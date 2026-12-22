import os, sys, itertools
ME = os.path.dirname(os.path.abspath(__file__)); M3 = os.path.join(ME, "..", "bbh-match3b"); sys.path.insert(0, M3)
os.chdir(M3); src = open("analyze.py").read().split("M = {st")[0]; __file__ = os.path.join(M3, "analyze.py"); exec(src)
def pair_agree(xs):
    n = len(xs); return sum(a is not None and a == b for a, b in itertools.combinations(xs, 2)) / (n * (n - 1) / 2)
def pooled(a, b):
    f = sum(pred[a][u] == gold[u] and pred[b][u] != gold[u] for u in uids); bk = sum(pred[a][u] != gold[u] and pred[b][u] == gold[u] for u in uids)
    return f"pooled {a} vs {b}: fixed {f} broken {bk} p={sign_p(f, bk):.3g}"
out = []; route = {}
for t in tasks:
    U = [u for u in uids if task[u] == t]
    ac = sum(pair_agree(COTV[u]["ans"][:10]) for u in U) / len(U)
    ap = sum(BP["H1"][u]["pal"] is not None and BP["H1"][u]["pal"] == BP["H2"][u]["pal"] for u in U) / len(U)
    route[t] = "PAL" if ap > ac else "COT"
    out.append(f"{t[:28]:28s} agreeCoT {ac:.2f} agreePAL {ap:.2f} -> {route[t]} | acc HG2_22 {(macro(pred['HG2_22_H1'],[t])+macro(pred['HG2_22_H2'],[t]))/2:.1f} CV10 {macro(pred['CV10'],[t]):.1f} S3G {macro(pred['S3G'],[t]):.1f}")
pred["CV5"] = {u: vote(COTV[u]["ans"][:5], []) for u in uids}
for cv in ("CV10", "CV5"):
    for s in BS:
        pred[f"R_{cv}_{s}"] = {u: (pred[f"HG2_22_{s}"][u] if route[task[u]] == "PAL" else pred[cv][u]) for u in uids}
    r = sum(macro(pred[f"R_{cv}_{s}"], tasks) for s in BS) / len(BS)
    out.append(f"router(PAL vs {cv}) ALL22 macro {r:.1f} (bar 57.1); S3G {macro(pred['S3G'], tasks):.1f}; HG2_22 {sum(macro(pred[f'HG2_22_{s}'], tasks) for s in BS)/len(BS):.1f}; {cv} {macro(pred[cv], tasks):.1f}")
    for s in BS: out.append("  " + pooled(f"R_{cv}_{s}", "S3G"))
print("\n".join(out)); open(os.path.join(ME, "results.txt"), "w").write("\n".join(out) + "\n")
# token accounting (M5 bar: <= 5x 3B greedy tokens; 1.5B tokens counted as-is, not size-adjusted)
t3 = sum(S3G[u]["ntok"] for u in uids) / len(uids)
for cv, k in (("CV10", 10), ("CV5", 5)):
    tr = sum((COTV[u]["ntok"][0] + BP["H1"][u]["ntok"]) if route[task[u]] == "PAL" else sum(COTV[u]["ntok"][:k]) for u in uids) / len(uids)
    o = f"tokens/item: router({cv}) {tr:.0f} vs S3G {t3:.0f} = {tr/t3:.1f}x (routing probe on both PAL seeds not counted)"; print(o); open(os.path.join(ME, "results.txt"), "a").write(o + "\n")
