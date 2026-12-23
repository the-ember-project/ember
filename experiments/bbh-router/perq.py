"""Exploratory (#98, after R1-R3): per-QUESTION routing (no task labels): use PAL if both trained adapters give the same
parsed answer, else CoT maj@10 (cascade in the spirit of MoT cascades, 2310.03094). Also cascade variant on 1 adapter + 1 CoT."""
import runpy, sys, io
_o = sys.stdout; sys.stdout = io.StringIO(); g = runpy.run_path("analyze.py"); sys.stdout = _o
pred, gold, task, uids, tasks, H, COTV, S3G, M = (g[k] for k in "pred gold task uids tasks H COTV S3G M".split())
macro, vote = g["macro"], g["vote"]
t3 = sum(S3G[u]["ntok"] for u in uids) / len(uids)
def rep(name, p, tok):
    m = macro(p); print(f"{name:42s} macro {m:.1f} (vs S3G {m-M['S3G']:+.1f}) tokens {tok:.0f} ({tok/t3:.2f}x)")
# A: two adapters agree -> PAL, else CoT maj@10
pA = {}; tA = 0
for u in uids:
    a, b = H["H1"][u]["pal"], H["H2"][u]["pal"]; tA += H["H1"][u]["ntok"] + H["H2"][u]["ntok"]
    if a is not None and a == b: pA[u] = a
    else: pA[u] = vote(COTV[u]["ans"][:10], []); tA += sum(COTV[u]["ntok"][:10])
rep("A: H1==H2 -> PAL else CoT maj@10", pA, tA / len(uids))
print("   share routed to PAL:", round(sum(H['H1'][u]['pal'] is not None and H['H1'][u]['pal'] == H['H2'][u]['pal'] for u in uids) / len(uids), 3))
# B: per seed, PAL == CoT sample1 -> that, else CoT maj@10 (one adapter only)
for s in ("H1", "H2"):
    p = {}; t = 0
    for u in uids:
        a, c = H[s][u]["pal"], COTV[u]["ans"][0]; t += H[s][u]["ntok"] + COTV[u]["ntok"][0]
        if a is not None and a == c: p[u] = a
        else: p[u] = vote(COTV[u]["ans"][:10], []); t += sum(COTV[u]["ntok"][1:10])
    rep(f"B_{s}: PAL==CoT1 -> it, else CoT maj@10", p, t / len(uids))
# C: per seed, PAL parsed -> HG2 (PAL), else CoT maj@10
for s in ("H1", "H2"):
    p = {}; t = 0
    for u in uids:
        a = H[s][u]["pal"]; t += H[s][u]["ntok"]
        if a is not None: p[u] = a
        else: p[u] = vote(COTV[u]["ans"][:10], []); t += sum(COTV[u]["ntok"][:10])
    rep(f"C_{s}: PAL parsed -> PAL else CoT maj@10", p, t / len(uids))
# D: per-task route (as R), but on PAL-routed tasks fall back to CoT maj@10 when PAL abstains (instead of 1 CoT sample)
route = g["route"]
for s in ("H1", "H2"):
    p = {}; t = 0
    for u in uids:
        a = H[s][u]["pal"]
        if route[task[u]] == "PAL":
            t += H[s][u]["ntok"]
            if a is not None: p[u] = a; continue
        p[u] = vote(COTV[u]["ans"][:10], []); t += sum(COTV[u]["ntok"][:10])
    rep(f"D_{s}: task route, PAL-abstain -> CoT maj@10", p, t / len(uids))
