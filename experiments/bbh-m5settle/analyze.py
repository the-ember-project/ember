"""bbh-m5settle analysis (R1-R3 + validity, per README). Usage: python analyze.py -> results.txt
Route per task from the unlabelled PROBE items (30/task, never trained on): agreeCoT = mean pairwise agreement of the 2 base CoT
samples (COTP), agreePAL = fraction of probe items where H1 and H2 PAL greedy give the same parsed answer. PAL if agreePAL >
agreeCoT. Router on held items = HG2 (that seed's PAL greedy + CoT sample 1, PAL weight 2) or CV10 (CoT maj@10), as bbh-router.
Tokens: all routed tokens on held items + ALL probe tokens (COTP + H1 + H2 on probe items), divided by S3G tokens on held items.
Env M5_DIR overrides the job-output dir (fake-data tests)."""
import glob, gzip, itertools, json, math, os, random
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
HD = os.environ.get("M5_DIR", os.path.join(HERE, "gpu-output"))
D3 = os.path.join(HERE, "..", "bbh-router-3b", "gpu-output", "out3b")
def L(d, p):
    for f in (os.path.join(d, p), os.path.join(d, p + ".gz")):
        if os.path.exists(f): return {r["uid"]: r for r in map(json.loads, (gzip.open if f.endswith(".gz") else open)(f, "rt"))}
    return {}
COTV = {r["uid"]: r for f in sorted(glob.glob(os.path.join(HERE, "..", "bbh-hybrid", "gpu-output", "eval_COTV.s*.jsonl.gz"))) for r in map(json.loads, gzip.open(f, "rt"))}
S3G = L(D3, "eval_S3G.jsonl"); COTP = L(HD, "eval_COTP.jsonl")
Hall = {s: L(HD, f"eval_{s}.jsonl") for s in ("H1", "H2")}
H = {s: {u: r for u, r in Hall[s].items() if r["split"] == "held"} for s in Hall}
HP = {s: {u: r for u, r in Hall[s].items() if r["split"] == "probe"} for s in Hall}
uids = [u for u in COTV if u in S3G and all(u in H[s] for s in H)]
puids = [u for u in COTP if all(u in HP[s] for s in HP)]
task = {u: COTV[u]["task"] for u in uids}; gold = {u: COTV[u]["gold"] for u in uids}
ptask = {u: COTP[u]["task"] for u in puids}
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
def acc(p, t, U=None): U = [u for u in uids if task[u] == t]; return 100 * sum(p[u] == gold[u] for u in U) / len(U)
def macro(p): return sum(acc(p, t) for t in tasks) / len(tasks)
def pair_agree(xs):
    n = len(xs); return sum(a is not None and a == b for a, b in itertools.combinations(xs, 2)) / (n * (n - 1) / 2)
out = [f"held items {len(uids)} (COTV {len(COTV)}, S3G {len(S3G)}, H {[len(H[s]) for s in H]}); probe items {len(puids)} (COTP {len(COTP)}); tasks {len(tasks)}"]
for s in H:
    f = os.path.join(HD, f"train_log_{s}.json")
    if os.path.exists(f):
        j = json.load(open(f)); st = j.get("stats", {})
        out.append(f"train {s}: steps {j.get('steps')}, pairs {sum(v for k, v in st.items() if k.endswith('_pairs'))} (capped_to {st.get('capped_to')}), last (dpo,nll,acc,margin) {j.get('last')}  [valid: pairs>=300, margin<25]")
    out.append(f"{s} PAL unparsed held {100*sum(H[s][u]['pal'] is None for u in uids)/len(uids):.1f}% (<=40)")
out.append(f"COTP unparsed {100*sum(x is None for u in puids for x in COTP[u]['ans'])/max(1, 2*len(puids)):.1f}% | S3G unparsed {100*sum(S3G[u]['ans'] is None for u in uids)/len(uids):.1f}%")
pred = {"S3G": {u: S3G[u]["ans"] for u in uids}, "CV10": {u: vote(COTV[u]["ans"][:10], []) for u in uids}}
for s in H: pred[f"HG_{s}"] = {u: vote(COTV[u]["ans"][:1], [H[s][u]["pal"]]) for u in uids}
route = {}; R3 = 0
for t in tasks:
    P = [u for u in puids if ptask[u] == t]
    ac = sum(pair_agree(COTP[u]["ans"]) for u in P) / max(1, len(P))
    ap = sum(HP["H1"][u]["pal"] is not None and HP["H1"][u]["pal"] == HP["H2"][u]["pal"] for u in P) / max(1, len(P))
    route[t] = "PAL" if ap > ac else "COT"
    hg = sum(acc(pred[f"HG_{s}"], t) for s in H) / 2; cv = acc(pred["CV10"], t)
    ok = (hg >= cv) if route[t] == "PAL" else (cv >= hg); R3 += ok
    out.append(f"{t[:28]:28s} n_probe {len(P):3d} agreeCoT {ac:.2f} agreePAL {ap:.2f} -> {route[t]} {'ok' if ok else 'MISS'} | HG2 {hg:.1f} CV10 {cv:.1f} S3G {acc(pred['S3G'], t):.1f}")
for s in H: pred[f"R_{s}"] = {u: pred[f"HG_{s}"][u] if route[task[u]] == "PAL" else pred["CV10"][u] for u in uids}
M = {a: macro(p) for a, p in pred.items()}
Rm = (M["R_H1"] + M["R_H2"]) / 2; HGm = (M["HG_H1"] + M["HG_H2"]) / 2
T3 = sum(S3G[u]["ntok"] for u in uids)
# routed tokens per seed (seed s uses its own adapter on PAL-routed tasks); report the mean over seeds
TR = {s: sum(COTV[u]["ntok"][0] + H[s][u]["ntok"] if route[task[u]] == "PAL" else sum(COTV[u]["ntok"][:10]) for u in uids) for s in H}
TP = sum(sum(COTP[u]["ntok"]) + HP["H1"][u]["ntok"] + HP["H2"][u]["ntok"] for u in puids)
tr = sum(TR.values()) / len(TR)
ratio = (tr + TP) / T3
out.append("macro: " + ", ".join(f"{a} {v:.1f}" for a, v in M.items()) + f" | router mean {Rm:.1f}, HG2 mean {HGm:.1f}")
out.append(f"tokens: routed {tr/len(uids):.0f}/item ({tr/T3:.2f}x S3G {T3/len(uids):.0f}); probe total {TP} = {TP/len(uids):.0f}/held item; ALL {ratio:.2f}x")
for s in H:
    f = sum(pred[f"R_{s}"][u] == gold[u] and pred["S3G"][u] != gold[u] for u in uids); b = sum(pred[f"R_{s}"][u] != gold[u] and pred["S3G"][u] == gold[u] for u in uids)
    out.append(f"pooled R_{s} vs S3G: fixed {f} broken {b} p={sign_p(f, b):.3g} (descriptive); R_{s} - S3G {M[f'R_{s}']-M['S3G']:+.1f}")
gap = Rm - M["S3G"]
out.append(f"R1a accuracy: router - S3G = {gap:+.1f} (>= -2.0): {'PASS' if gap >= -2.0 else 'FAIL'}")
out.append(f"R1b tokens incl. probe: {ratio:.2f}x (<= 5.0): {'PASS' if ratio <= 5 else 'FAIL'}")
out.append(f"R1 (both): {'PASS' if gap >= -2.0 and ratio <= 5 else 'FAIL'}")
best = max(HGm, M["CV10"])
out.append(f"R2 router - max(HG2 {HGm:.1f}, CV10 {M['CV10']:.1f}) = {Rm-best:+.1f} (>= +1.0): {'PASS' if Rm - best >= 1 else 'FAIL'}")
out.append(f"R3 probe route picks the better held method on {R3}/{len(tasks)} tasks (>= 16): {'PASS' if R3 >= 16 else 'FAIL'}")
# descriptive: stratified bootstrap CI of router(seed mean) - S3G
rng = random.Random(10899); by = {t: [u for u in uids if task[u] == t] for t in tasks}; bs = []
for _ in range(1000):
    d = 0
    for t in tasks:
        U = [rng.choice(by[t]) for _ in by[t]]
        d += sum((sum(pred[f"R_{s}"][u] == gold[u] for s in H) / 2) - (pred["S3G"][u] == gold[u]) for u in U) / len(U)
    bs.append(100 * d / len(tasks))
bs.sort(); out.append(f"bootstrap 95% CI router - S3G: [{bs[25]:+.1f}, {bs[974]:+.1f}] (descriptive)")
print("\n".join(out)); open(os.path.join(HERE, "results.txt"), "w").write("\n".join(out) + "\n")
