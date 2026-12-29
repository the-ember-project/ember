"""bbh-xpanel analysis (prediction in README). Usage: python analyze.py [dir]  (default gpu-output/)"""
import gzip, json, math, os, sys
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "gpu-output")
OWNF = os.path.join(HERE, "..", "bbh-rmpilot", "gpu-output", "gen.jsonl.gz")
S3 = os.path.join(HERE, "..", "bbh-router-3b", "gpu-output", "out3b", "eval_S3G.jsonl.gz")
PRIMARY = ["q25", "q3", "sm", "ll", "gr"]; EXTRA = ["gm"]
def load(f): return {r["uid"]: r for r in map(json.loads, gzip.open(f, "rt"))}
G = {"q25": load(OWNF)}
for m in PRIMARY[1:] + EXTRA:
    f = os.path.join(D, f"gen_{m}.jsonl.gz")
    if os.path.exists(f): G[m] = load(f)
S3G = load(S3) if os.path.exists(S3) else {}
uids = sorted(G["q25"]); tasks = sorted({G["q25"][u]["task"] for u in uids})
def vote(ans):   # plurality; ties -> earliest; None never wins
    c = defaultdict(int); first = {}
    for i, a in enumerate(ans):
        if a is None: continue
        c[a] += 1; first.setdefault(a, i)
    return max(c, key=lambda a: (c[a], -first[a])) if c else None
def sign_p(f, b):
    n = f + b; k = min(f, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
out = []
prim = [m for m in PRIMARY if m in G]; valid = []
for m in G:
    miss = [u for u in uids if u not in G[m]]
    A = [a for u in uids if u in G[m] for a in G[m][u]["ans"]]
    un = 100 * sum(a is None for a in A) / max(1, len(A))
    ok = not miss and un <= 25
    if ok and m in PRIMARY: valid.append(m)
    nt = [n for u in uids if u in G[m] for n in G[m][u]["ntok"]]
    out.append(f"{m}: items {len(uids)-len(miss)}/{len(uids)}, unparsed {un:.1f}% (member valid <=25%: {ok}), mean tokens {sum(nt)/max(1,len(nt)):.0f}")
out.append(f"primary panel members present: {prim}; valid: {valid} (of {PRIMARY})")
prim = [m for m in PRIMARY if m in valid]   # run 2: the panel uses valid members only (run-1 code used every present member)
VALID_RUN = "q25" in valid and len(valid) >= 4   # run 2 gate: >=3 of the 4 new members valid, else no verdicts
def sel(u):
    s = {}
    for m in G:
        if u in G[m]:
            s[f"MAJ8_{m}"] = vote(G[m][u]["ans"]); s[f"S1_{m}"] = G[m][u]["ans"][0]
            if len(G[m][u]["ans"]) > 1: s[f"S1b_{m}"] = G[m][u]["ans"][1]
    s["PANEL"] = vote([a for m in prim for a in G[m][u]["ans"][:2]])
    s["PANEL_EXT"] = vote([a for m in prim if m != "q25" for a in G[m][u]["ans"][:2]])
    s["PANEL_ALL"] = vote([a for m in prim for a in G[m][u]["ans"]])
    s["PANEL_GM"] = vote([a for m in prim + [x for x in EXTRA if x in G] for a in G[m][u]["ans"][:2]])
    if u in S3G: s["S3G"] = S3G[u]["ans"]
    return s
per = defaultdict(lambda: defaultdict(list)); fb = [0, 0]; cov = [0, 0]
for u in uids:
    g = G["q25"][u]["gold"]; t = G["q25"][u]["task"]; s = sel(u)
    for k, v in s.items(): per[k][t].append(v == g)
    own, pan = s["MAJ8_q25"], s["PANEL"]
    if pan != own:
        fb[0] += pan == g; fb[1] += own == g
        if pan is not None and pan in G["q25"][u]["ans"]:   # usable DPO pair: chosen = own sample with panel answer
            cov[0] += 1; cov[1] += pan == g
keys = [k for k in per]
macro = {k: 100 * sum(sum(per[k][t]) / len(per[k][t]) for t in tasks) / len(tasks) for k in keys if all(per[k][t] for t in tasks)}
show = [f"MAJ8_{m}" for m in G]  # MAJ8 = vote over all k samples (k=2 for new members in run 2)
show = show + ["PANEL", "PANEL_EXT", "PANEL_ALL", "PANEL_GM", "S3G"]
show = [k for k in show if k in macro]
out.append("\nper-task accuracy (%)\n" + "task".ljust(38) + "".join(k.replace("MAJ8_", "M_")[:9].rjust(10) for k in show))
for t in tasks: out.append(t.ljust(38) + "".join(f"{100*sum(per[k][t])/len(per[k][t]):10.1f}" for k in show))
out.append("MACRO".ljust(38) + "".join(f"{macro[k]:10.1f}" for k in show))
out.append("S1 (single sample) macro: " + ", ".join(f"{m} {macro['S1_'+m]:.1f}" for m in G))
def sacc(m):   # mean single-sample accuracy (macro) over all of the member's samples
    return 100 * sum(sum(sum(a == G[m][u]["gold"] for a in G[m][u]["ans"]) / len(G[m][u]["ans"]) for u in uids if G[m][u]["task"] == t)
                     / sum(G[m][u]["task"] == t for u in uids) for t in tasks) / len(tasks) if all(u in G[m] for u in uids) else float("nan")
SACC = {m: sacc(m) for m in G}
out.append("mean single-sample accuracy (macro, all samples): " + ", ".join(f"{m} {v:.1f}" for m, v in SACC.items()))
own = macro["MAJ8_q25"]; pan = macro["PANEL"]
out.append(f"\npooled PANEL vs OWN MAJ8 on disagreements: panel right {fb[0]}, own right {fb[1]}, p={sign_p(*fb):.4g}")
out.append(f"usable overrule pairs (panel != own, panel answer among own samples): {cov[0]}, panel right in {cov[1]}"
           f" ({100*cov[1]/max(1,cov[0]):.0f}%)")
if not VALID_RUN:
    out.append(f"\nINVALID RUN: only {len(valid)} valid members {valid} (need q25 + >=3 new); no verdicts.")
else:
    out.append("\nVERDICTS (confirmatory, run 2):")
    out.append(f"P1 PANEL - OWN MAJ8 = {pan-own:+.1f} (>= +5.0): {'PASS' if pan-own >= 5 else 'FAIL'}")
    newv = [m for m in valid if m != "q25"]; bm = max(newv, key=lambda m: SACC[m])
    d2 = SACC[bm] - SACC["q25"]
    out.append(f"P2' best new member single-sample acc ({bm} {SACC[bm]:.1f}) - q25 ({SACC['q25']:.1f}) = {d2:+.1f} (>= +5.0): "
               f"{'PASS' if d2 >= 5 else 'FAIL'}; descriptive: {bm} single-sample - OWN MAJ8 = {SACC[bm]-own:+.1f}")
    out.append(f"P3 disagreement sign test panel {fb[0]} vs own {fb[1]}, p={sign_p(*fb):.3g} (panel more and p<.05): "
               f"{'PASS' if fb[0] > fb[1] and sign_p(*fb) < .05 else 'FAIL'}")
if "S3G" in macro: out.append(f"descriptive: PANEL - S3G (3B greedy) {pan-macro['S3G']:+.1f}; PANEL_EXT - OWN {macro['PANEL_EXT']-own:+.1f}")
print("\n".join(out))
