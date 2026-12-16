"""bbh-autofmt pilot analysis (exploratory). Reads gpu-output/auto.s*.jsonl.gz (or argv[1] dir) + bbh-hybrid saved BASE arms."""
import glob, gzip, json, os, sys
from collections import Counter
H = os.path.dirname(os.path.abspath(__file__)); HY = os.path.join(H, "..", "bbh-hybrid")
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, "gpu-output")
A = [r for f in sorted(glob.glob(os.path.join(D, "auto.s*.jsonl.gz"))) for r in map(json.loads, gzip.open(f, "rt"))]
L = lambda p: {r["uid"]: r for r in map(json.loads, open(p))}
COTG = L(os.path.join(HY, "run1-output", "eval_COTG.jsonl")); PALB = L(os.path.join(HY, "run1-output", "eval_BASE.jsonl"))
COTV = {r["uid"]: r for f in glob.glob(os.path.join(HY, "gpu-output", "eval_COTV.s*.jsonl.gz")) for r in map(json.loads, gzip.open(f, "rt"))}
def vote(xs):
    c = Counter(x for x in xs if x); return c.most_common(1)[0][0] if c else None
pct = lambda a, b: 100.0 * a / max(1, b)
tasks = list(dict.fromkeys(r["task"] for r in A)); M = {k: [] for k in ("cotg", "cv10", "palg", "ga", "gb", "va", "orac")}
print("| task | code% gA | code% gB | code% samp | acc code samp | acc text samp | COT_G | CV10 | PAL_G | gA | gB | vote6 | train lab cov/prec | vote code% |")
for t in tasks:
    R = [r for r in A if r["task"] == t]; Hd = [r for r in R if r["split"] == "held"]; Tr = [r for r in R if r["split"] == "train"]
    ss = [(a, f, r["gold"]) for r in R for a, f in zip(r["s"], r["fs"])]
    cs = [x for x in ss if x[1] == "P"]; ts = [x for x in ss if x[1] == "C"]
    acc = lambda key: pct(sum(r[key] == r["gold"] for r in Hd), len(Hd))
    va = pct(sum(vote(r["s"]) == r["gold"] for r in Hd), len(Hd))
    vf = [r["fs"][r["s"].index(vote(r["s"]))] for r in R if vote(r["s"])]
    labs = [(vote(r["s"]), r["gold"]) for r in Tr if vote(r["s"]) and Counter(r["s"])[vote(r["s"])] >= 4]
    ref = lambda D_, f: pct(sum(f(D_[r["uid"]]) == r["gold"] for r in Hd if r["uid"] in D_), sum(r["uid"] in D_ for r in Hd))
    cg = ref(COTG, lambda x: x["ans"]); cv = ref(COTV, lambda x: vote(x["ans"])); pg = ref(PALB, lambda x: x["pal"])
    for k, v in zip(M, (cg, cv, pg, acc("ga"), acc("gb"), va, max(cg, pg))): M[k].append(v)
    print(f"| {t[:26]} | {pct(sum(r['fga']=='P' for r in R), len(R)):.0f} | {pct(sum(r['fgb']=='P' for r in R), len(R)):.0f} | {pct(len(cs), len(ss)):.0f} | "
          f"{pct(sum(a==g for a,_,g in cs), len(cs)):.0f} (n{len(cs)}) | {pct(sum(a==g for a,_,g in ts), len(ts)):.0f} (n{len(ts)}) | {cg:.1f} | {cv:.1f} | {pg:.1f} | "
          f"{acc('ga'):.1f} | {acc('gb'):.1f} | {va:.1f} | {pct(len(labs), len(Tr)):.0f}/{pct(sum(a==g for a,g in labs), len(labs)):.0f} | {pct(vf.count('P'), len(vf)):.0f} |")
mac = lambda k: sum(M[k]) / max(1, len(M[k]))
print("macro (held):", {k: round(mac(k), 1) for k in M}, "(orac = better of COT_G/PAL_G per task)")
unp = pct(sum(x is None for r in A for x in [r["ga"]] + r["s"]), sum(1 + len(r["s"]) for r in A))
cap = pct(sum(n >= 1020 for r in A for n in r["ntok"]), sum(len(r["ntok"]) for r in A))
print(f"unparsed (gA+samples) {unp:.1f}%  cap hits {cap:.1f}%  items {len(A)}")
