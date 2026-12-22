"""bbh-router analysis (R1-R3 + validity, per README). Usage: python analyze.py  -> results.txt
Env ROUTER_H / ROUTER_3B override the job-output dirs (for fake-data tests)."""
import glob, gzip, itertools, json, math, os, sys
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
HD = os.environ.get("ROUTER_H", os.path.join(HERE, "gpu-output"))
D3 = os.environ.get("ROUTER_3B", os.path.join(HERE, "..", "bbh-router-3b", "gpu-output", "out3b"))
def L(d, p):
    for f in (os.path.join(d, p), os.path.join(d, p + ".gz")):
        if os.path.exists(f): return {r["uid"]: r for r in map(json.loads, (gzip.open if f.endswith(".gz") else open)(f, "rt"))}
COTV = {r["uid"]: r for f in sorted(glob.glob(os.path.join(HERE, "..", "bbh-hybrid", "gpu-output", "eval_COTV.s*.jsonl.gz"))) for r in map(json.loads, gzip.open(f, "rt"))}
H = {s: L(HD, f"eval_{s}.jsonl") for s in ("H1", "H2")}; S3G = L(D3, "eval_S3G.jsonl")
uids = [u for u in COTV if u in S3G and all(u in H[s] for s in H)]
task = {u: COTV[u]["task"] for u in uids}; gold = {u: COTV[u]["gold"] for u in uids}
tasks = list(dict.fromkeys(task[u] for u in uids))
def vote(cot, pal, w=2.0):
    c = Counter()
    for x in cot:
        if x: c[x] += 1
    for x in pal:
        if x: c[x] += w
    return c.most_common(1)[0][0] if c else None
def sign_p(f, b):
    n = f + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(f, b) + 1)) / 2 ** n)
def acc(p, t): U = [u for u in uids if task[u] == t]; return 100 * sum(p[u] == gold[u] for u in U) / len(U)
def macro(p): return sum(acc(p, t) for t in tasks) / len(tasks)
def pair_agree(xs):
    n = len(xs); return sum(a is not None and a == b for a, b in itertools.combinations(xs, 2)) / (n * (n - 1) / 2)
out = [f"items {len(uids)}, tasks {len(tasks)} (COTV {len(COTV)}, S3G {len(S3G)}, H {[len(H[s]) for s in H]})"]
# validity
for s in H:
    f = os.path.join(HD, f"train_log_{s}.json")
    if os.path.exists(f):
        j = json.load(open(f)); out.append(f"train {s}: steps {j.get('steps')}, stats {j.get('stats')}, last (dpo,nll,acc,margin) {j.get('last')}  [valid: pairs>=300, margin<25]")
    out.append(f"{s} PAL unparsed {100*sum(H[s][u]['pal'] is None for u in uids)/len(uids):.1f}% (<=40)")
out.append(f"S3G unparsed {100*sum(S3G[u]['ans'] is None for u in uids)/len(uids):.1f}% (<=25)")
pred = {"S3G": {u: S3G[u]["ans"] for u in uids}, "CV10": {u: vote(COTV[u]["ans"][:10], []) for u in uids}}
for s in H: pred[f"HG_{s}"] = {u: vote(COTV[u]["ans"][:1], [H[s][u]["pal"]]) for u in uids}
route = {}; R3 = 0
for t in tasks:
    U = [u for u in uids if task[u] == t]
    ac = sum(pair_agree(COTV[u]["ans"][:10]) for u in U) / len(U)
    ap = sum(H["H1"][u]["pal"] is not None and H["H1"][u]["pal"] == H["H2"][u]["pal"] for u in U) / len(U)
    route[t] = "PAL" if ap > ac else "COT"
    hg = sum(acc(pred[f"HG_{s}"], t) for s in H) / 2; cv = acc(pred["CV10"], t)
    ok = (hg >= cv) if route[t] == "PAL" else (cv >= hg); R3 += ok
    out.append(f"{t[:28]:28s} agreeCoT {ac:.2f} agreePAL {ap:.2f} -> {route[t]} {'ok' if ok else 'MISS'} | HG2_22 {hg:.1f} CV10 {cv:.1f} S3G {acc(pred['S3G'], t):.1f}")
for s in H: pred[f"R_{s}"] = {u: pred[f"HG_{s}"][u] if route[task[u]] == "PAL" else pred["CV10"][u] for u in uids}
M = {a: macro(p) for a, p in pred.items()}
Rm = (M["R_H1"] + M["R_H2"]) / 2; HGm = (M["HG_H1"] + M["HG_H2"]) / 2
t3 = sum(S3G[u]["ntok"] for u in uids) / len(uids)
tr = sum(sum(COTV[u]["ntok"][:1]) + H["H1"][u]["ntok"] if route[task[u]] == "PAL" else sum(COTV[u]["ntok"][:10]) for u in uids) / len(uids)
probe = sum(H["H2"][u]["ntok"] for u in uids) / len(uids)
out.append("macro: " + ", ".join(f"{a} {v:.1f}" for a, v in M.items()) + f" | router mean {Rm:.1f}, HG2_22 mean {HGm:.1f}")
out.append(f"tokens/item: router {tr:.0f} ({tr/t3:.2f}x S3G {t3:.0f}); with second-adapter probe {tr+probe:.0f} ({(tr+probe)/t3:.2f}x)")
for s in H:
    f = sum(pred[f"R_{s}"][u] == gold[u] and pred["S3G"][u] != gold[u] for u in uids); b = sum(pred[f"R_{s}"][u] != gold[u] and pred["S3G"][u] == gold[u] for u in uids)
    out.append(f"pooled R_{s} vs S3G: fixed {f} broken {b} p={sign_p(f, b):.3g}")
r1 = Rm - M["S3G"] >= -2.0 and tr / t3 <= 5
out.append(f"R1 router-S3G = {Rm-M['S3G']:+.1f} (>= -2.0) and tokens {tr/t3:.2f}x (<= 5): {'PASS' if r1 else 'FAIL'}")
best = max(HGm, M["CV10"])
out.append(f"R2 router - max(HG2_22 {HGm:.1f}, CV10 {M['CV10']:.1f}) = {Rm-best:+.1f} (>= +1.0): {'PASS' if Rm - best >= 1 else 'FAIL'}")
out.append(f"R3 router picks better method on {R3}/{len(tasks)} tasks (>= 16): {'PASS' if R3 >= 16 else 'FAIL'}")
print("\n".join(out)); open(os.path.join(HERE, "results.txt"), "w").write("\n".join(out) + "\n")
