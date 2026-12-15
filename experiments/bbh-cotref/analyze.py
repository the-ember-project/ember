"""bbh-cotref analysis: macro accuracy over 12 tasks; G1-3 PAL greedy (bbh-gated2) vs BASE CoT greedy / maj@7."""
import json, os, sys
from collections import Counter
from math import comb
H = os.path.dirname(os.path.abspath(__file__))
OUTD = os.environ.get("CR_OUT", os.path.join(H, "gpu-output"))
GD = os.path.join(H, "..", "bbh-gated2", "gpu-output")
IN = ["tracking_shuffled_objects_five_objects", "tracking_shuffled_objects_seven_objects", "object_counting",
      "reasoning_about_colored_objects", "boolean_expressions", "multistep_arithmetic_two"]
def rd(p): return [json.loads(l) for l in open(p)]
def sign_p(f, b):
    n = f + b; k = min(f, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
def vote(xs):
    c = Counter(x for x in xs if x is not None)
    return c.most_common(1)[0][0] if c else None

arms = {}
for a in ("BASE", "G1", "G2", "G3"):
    arms["PAL_" + a if a == "BASE" else a] = {r["uid"]: (r["task"], r["pal"] == r["gold"]) for r in rd(os.path.join(GD, f"eval_{a}.jsonl"))}
cg = rd(os.path.join(OUTD, "eval_COTG.jsonl")); cv = rd(os.path.join(OUTD, "eval_COTV.jsonl"))
arms["COT_G"] = {r["uid"]: (r["task"], r["ans"] == r["gold"]) for r in cg}
arms["COT_V7"] = {r["uid"]: (r["task"], vote(r["ans"]) == r["gold"]) for r in cv}
uids = sorted(set.intersection(*[set(v) for v in arms.values()]))
print(f"common items {len(uids)} (COT_G {len(cg)})")
tasks = list(dict.fromkeys(arms["COT_G"][u][0] for u in uids))
OUT = [t for t in tasks if t not in IN]
def acc(arm, ts): 
    per = {t: 100 * sum(arms[arm][u][1] for u in uids if arms[arm][u][0] == t) / sum(arms[arm][u][0] == t for u in uids) for t in ts}
    return sum(per.values()) / len(per), per
names = ["PAL_BASE", "COT_G", "COT_V7", "G1", "G2", "G3"]
L = ["| task | n | unparsed CoT-G | cap CoT-G | " + " | ".join(names) + " | Gmean |", "|" + "---|" * (len(names) + 5)]
for t in tasks:
    R = [r for r in cg if r["task"] == t]
    un = 100 * sum(r["ans"] is None for r in R) / len(R); cap = 100 * sum(r["ntok"] >= 1020 for r in R) / len(R)
    v = [acc(n, [t])[0] for n in names]
    L.append(f"| {t[:28]} | {len(R)} | {un:.1f} | {cap:.1f} | " + " | ".join(f"{x:.1f}" for x in v) + f" | {sum(v[3:])/3:.1f} |")
out = ["\n".join(L), ""]
res = {}
for lab, ts in (("ALL12", tasks), ("IN6", [t for t in tasks if t in IN]), ("OUT6", OUT)):
    m = {n: acc(n, ts)[0] for n in names}; m["Gmean"] = (m["G1"] + m["G2"] + m["G3"]) / 3; res[lab] = m
    out.append(f"{lab} macro: " + ", ".join(f"{n} {v:.1f}" for n, v in m.items()))
unp = 100 * sum(r["ans"] is None for r in cg) / len(cg); capall = 100 * sum(r["ntok"] >= 1020 for r in cg) / len(cg)
unv = 100 * sum(x is None for r in cv for x in r["ans"]) / sum(len(r["ans"]) for r in cv)
out.append(f"CoT greedy unparsed {unp:.1f}% (max per task {max(100*sum(r['ans'] is None for r in cg if r['task']==t)/sum(r['task']==t for r in cg) for t in tasks):.1f}%), cap hits {capall:.1f}%; CoT samples unparsed {unv:.1f}%")
out.append(f"mean ntok CoT greedy {sum(r['ntok'] for r in cg)/len(cg):.0f}")
for g in ("G1", "G2", "G3"):
    for ref in ("COT_G", "COT_V7"):
        f = sum(arms[g][u][1] and not arms[ref][u][1] for u in uids); b = sum(arms[ref][u][1] and not arms[g][u][1] for u in uids)
        out.append(f"pooled items {g} vs {ref}: fixed {f} broken {b} p={sign_p(f, b):.3g}")
A = res["ALL12"]; O = res["OUT6"]
ntw = sum(acc("COT_G", [t])[0] > sum(acc(g, [t])[0] for g in ("G1", "G2", "G3")) / 3 for t in tasks)
out += ["", f"H1 Gmean {A['Gmean']:.1f} - COT_G {A['COT_G']:.1f} = {A['Gmean']-A['COT_G']:+.1f} (>= +5): {'PASS' if A['Gmean']-A['COT_G'] >= 5 else 'FAIL'}",
        f"H2 Gmean {A['Gmean']:.1f} - COT_V7 {A['COT_V7']:.1f} = {A['Gmean']-A['COT_V7']:+.1f} (>= 0): {'PASS' if A['Gmean'] >= A['COT_V7'] else 'FAIL'}",
        f"H3 tasks where CoT greedy > mean G: {ntw} (>= 3): {'PASS' if ntw >= 3 else 'FAIL'}",
        f"H4 OUT6 Gmean {O['Gmean']:.1f} - COT_G {O['COT_G']:.1f} = {O['Gmean']-O['COT_G']:+.1f} (>= 0): {'PASS' if O['Gmean'] >= O['COT_G'] else 'FAIL'}",
        f"validity: unparsed max-per-task <=10% and cap <=5%: see line above"]
s = "\n".join(out); print(s)
if not os.environ.get("CR_OUT"): open(os.path.join(H, "analysis.txt"), "w").write(s + "\n")
