"""Review response (2026-12-20, exploratory): per-arm unparsed rates and gain restricted to items BASE parsed."""
import json, os, math
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output")
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyze.py")).read().split("B = load")[0])
B = load("BASE"); A = {a: load(a) for a in ("G1", "G2")}
for g, tasks in {"IN": IN, "TRACK": TRK, "NONTRACK": NONTRK, "OUT": OUT}.items():
    s = [u for u, r in B.items() if r["task"] in tasks]
    up = lambda R, ss: 100 * sum(R[u]["pal"] is None for u in ss) / max(1, len(ss))
    sp = [u for u in s if B[u]["pal"] is not None]
    line = f"{g:8s} n={len(s)} unparsed BASE {up(B,s):.1f}% " + " ".join(f"{a} {up(R,s):.1f}%" for a, R in A.items())
    line += f" | BASE-parsed n={len(sp)} BASE {acc(B,sp):.1f} " + " ".join(f"{a} {acc(R,sp):.1f} (Δ{acc(R,sp)-acc(B,sp):+.1f})" for a, R in A.items())
    print(line)
    for a, R in A.items():
        fx_unp = sum(ok(R[u]) and B[u]["pal"] is None for u in s); fx_wrong = sum(ok(R[u]) and B[u]["pal"] is not None and not ok(B[u]) for u in s)
        br = sum(ok(B[u]) and not ok(R[u]) for u in s)
        print(f"   {a}: fixed from BASE-unparsed {fx_unp}, fixed from BASE-wrong-parsed {fx_wrong}, broken {br}; net share from unparsed {100*fx_unp/max(1,fx_unp+fx_wrong-br):.0f}%")
for t in IN:
    s = [u for u, r in B.items() if r["task"] == t]
    print(f"  {t[:24]:24s} unparsed BASE {sum(B[u]['pal'] is None for u in s)/len(s)*100:.0f}% G1 {sum(A['G1'][u]['pal'] is None for u in s)/len(s)*100:.0f}% G2 {sum(A['G2'][u]['pal'] is None for u in s)/len(s)*100:.0f}%")
