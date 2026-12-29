"""bbh-rmpilot analysis (prediction in README). Usage: python analyze.py [dir]  (default gpu-output/)"""
import gzip, json, math, os, sys
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "gpu-output")
rows = [json.loads(l) for l in gzip.open(os.path.join(D, "gen.jsonl.gz"), "rt")]
S3 = os.path.join(HERE, "..", "bbh-router-3b", "gpu-output", "out3b", "eval_S3G.jsonl.gz")
S3G = {r["uid"]: r for r in map(json.loads, gzip.open(S3, "rt"))} if os.path.exists(S3) else {}
def sig(x): return 1 / (1 + math.exp(-x))
def vote(ans, w):
    tot = defaultdict(float); first = {}
    for i, (a, x) in enumerate(zip(ans, w)):
        if a is None: continue
        tot[a] += x; first.setdefault(a, i)
    if not tot: return None
    return max(tot, key=lambda a: (tot[a], -first[a]))
def bon(ans, s):
    c = [(x, -i, a) for i, (a, x) in enumerate(zip(ans, s)) if a is not None]
    return max(c)[2] if c else None
def auroc(pos, neg):
    if not pos or not neg: return None
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
def sign_p(f, b):
    n = f + b; k = min(f, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
out = []
tasks = sorted({r["task"] for r in rows})
ns = sum(len(r["ans"]) for r in rows); unp = sum(a is None for r in rows for a in r["ans"])
out.append(f"items {len(rows)}, samples {ns}, unparsed {100*unp/ns:.1f}% (valid <=10%); tasks {len(tasks)}")
res = {}
for rm in ("rm17", "rm06"):
    f = os.path.join(D, f"rm_{rm}.json")
    if not os.path.exists(f): out.append(f"{rm}: missing"); continue
    R = json.load(open(f)); sc = R["scores"]
    out.append(f"{rm}: non-finite fp16 {R['n_nonfinite_fp16']}, final {R['n_nonfinite_final']} (valid: 0)")
    per = defaultdict(lambda: defaultdict(list)); pairs = defaultdict(lambda: [0, 0]); wi = []
    for r in rows:
        s = sc[r["uid"]]; A = r["ans"]; g = r["gold"]; t = r["task"]
        sel = {"MAJ8": vote(A, [1] * len(A)), "WSC8": vote(A, [sig(x) for x in s]), "BoN8": bon(A, s),
               "ORACLE8": g if g in A else None, "S1": A[0]}
        for k, v in sel.items(): per[t][k].append(v == g)
        if r["uid"] in S3G: per[t]["S3G"].append(S3G[r["uid"]]["ans"] == g)
        m, w = sel["MAJ8"] == g, sel["WSC8"] == g
        pairs[t][0] += (w and not m); pairs[t][1] += (m and not w)
        pos = [x for a, x in zip(A, s) if a is not None and a == g]; neg = [x for a, x in zip(A, s) if a is not None and a != g]
        if pos and neg: wi.append((auroc(pos, neg), len(pos) * len(neg)))
    keys = ["S1", "MAJ8", "WSC8", "BoN8", "ORACLE8", "S3G"]
    out.append(f"\n[{rm}] per-task accuracy (%)\n{'task':38s} n   " + " ".join(f"{k:>7s}" for k in keys) + "   fixed/broken WSC vs MAJ")
    mac = {}
    for t in tasks:
        acc = {k: 100 * sum(per[t][k]) / len(per[t][k]) if per[t][k] else float("nan") for k in keys}
        for k in keys: mac.setdefault(k, []).append(acc[k])
        out.append(f"{t:38s} {len(per[t]['MAJ8']):3d} " + " ".join(f"{acc[k]:7.1f}" for k in keys) + f"   {pairs[t][0]}/{pairs[t][1]}")
    M = {k: sum(v) / len(v) for k, v in mac.items()}
    out.append(f"{'MACRO':38s}     " + " ".join(f"{M[k]:7.1f}" for k in keys))
    F = sum(pairs[t][0] for t in tasks); Bk = sum(pairs[t][1] for t in tasks)
    wa = sum(a * n for a, n in wi) / max(1, sum(n for _, n in wi)); ua = sum(a for a, _ in wi) / max(1, len(wi))
    out.append(f"pooled WSC8 vs MAJ8: fixed {F} broken {Bk} p={sign_p(F, Bk):.3g}; within-item AUROC (pair-weighted) {wa:.3f}, "
               f"item-mean {ua:.3f} over {len(wi)} mixed items")
    res[rm] = (M, wa)
if "rm17" in res:
    M, wa = res["rm17"]
    out.append("\nVERDICTS (rm17, confirmatory):")
    out.append(f"P1 WSC8 - MAJ8 = {M['WSC8']-M['MAJ8']:+.1f} (>= +3.0): {'PASS' if M['WSC8']-M['MAJ8'] >= 3 else 'FAIL'}")
    out.append(f"P2 within-item AUROC = {wa:.3f} (>= 0.65): {'PASS' if wa >= 0.65 else 'FAIL'}")
    out.append(f"P3 ORACLE8 - MAJ8 = {M['ORACLE8']-M['MAJ8']:+.1f} (>= 15): {'PASS' if M['ORACLE8']-M['MAJ8'] >= 15 else 'FAIL'}")
    out.append(f"descriptive: BoN8 - MAJ8 {M['BoN8']-M['MAJ8']:+.1f}; WSC8 - S3G {M['WSC8']-M['S3G']:+.1f}")
print("\n".join(out))
