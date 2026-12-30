"""bbh-teacherdpo analysis (prediction in README). Usage: python analyze.py [dir]  (default gpu-output/)"""
import gzip, json, math, os, sys, glob
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "gpu-output")
OWN_MAJ8 = 38.2   # bbh-rmpilot, same 839 held items
def load(arm):
    f = os.path.join(D, f"eval_{arm}.jsonl.gz")
    if not os.path.exists(f): return None
    rows = []
    try:
        for line in gzip.open(f, "rt"):
            try: rows.append(json.loads(line))
            except Exception: pass
    except Exception: pass
    return {r["uid"]: r for r in rows}
def sign_p(f, b):
    n = f + b; k = min(f, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
E = {a: load(a) for a in ["BASE", "OWN1", "OWN2", "OWN3", "TCH1", "TCH2", "TCH3"]}
E = {a: v for a, v in E.items() if v}
if "BASE" not in E: print("INVALID: no BASE eval"); sys.exit(0)
uids = sorted(E["BASE"]); tasks = sorted({E["BASE"][u]["task"] for u in uids})
def macro(R):
    return 100 * sum(sum(R[u]["ans"] == R[u]["gold"] for u in uids if R[u]["task"] == t) / sum(R[u]["task"] == t for u in uids) for t in tasks) / len(tasks)
out = []; M = {}; valid = {}
out.append(f"{'arm':6s} {'items':>5s} {'macro':>6s} {'unpars%':>7s} {'cap':>4s} {'ntok':>5s} {'margin':>6s} {'pairs':>5s} {'chosen_ok':>9s}")
for a, R in E.items():
    if any(u not in R for u in uids): out.append(f"{a}: incomplete ({len(R)}/{len(uids)}), excluded"); continue
    M[a] = macro(R); un = 100 * sum(R[u]["ans"] is None for u in uids) / len(uids)
    cap = sum(R[u]["ntok"] >= 1024 for u in uids); nt = sum(R[u]["ntok"] for u in uids) / len(uids)
    tl = os.path.join(D, f"train_log_{a}.json"); mg = pr = ck = float("nan")
    if os.path.exists(tl):
        L = json.load(open(tl)); mg = L["last"][3]; pr = L["stats"].get("N", float("nan")); ck = L["stats"].get("chosen_correct", float("nan"))
    valid[a] = un <= 10 and not (mg == mg and mg > 25) and (a == "BASE" or (pr == pr and pr > 200))
    out.append(f"{a:6s} {len(R):5d} {M[a]:6.1f} {un:7.1f} {cap:4d} {nt:5.0f} {mg:6.1f} {pr:5} {ck:9.3f}  valid={valid[a]}")
out.append("\nper-task accuracy (%)")
out.append(f"{'task':38s}" + "".join(f"{a:>7s}" for a in M))
for t in tasks:
    U = [u for u in uids if E["BASE"][u]["task"] == t]
    out.append(f"{t:38s}" + "".join(f"{100*sum(E[a][u]['ans']==E[a][u]['gold'] for u in U)/len(U):7.1f}" for a in M))
own = [a for a in M if a.startswith("OWN") and valid[a]]; tch = [a for a in M if a.startswith("TCH") and valid[a]]
seeds = sorted({a[-1] for a in own} & {a[-1] for a in tch})   # paired seeds only (time guard drops both 3rd seeds together)
out.append(f"\nvalid OWN {own}; valid TCH {tch}; paired seeds used {seeds}")
if not seeds: print("\n".join(out)); print("INVALID: no paired valid OWN/TCH seeds"); sys.exit(0)
mo = sum(M["OWN" + s] for s in seeds) / len(seeds); mt = sum(M["TCH" + s] for s in seeds) / len(seeds); mb = M["BASE"]
out.append(f"per-seed TCH−OWN: " + ", ".join(f"s{s} {M['TCH'+s]-M['OWN'+s]:+.1f}" for s in seeds))
F = Bk = 0
for s in seeds:
    for u in uids:
        g = E["BASE"][u]["gold"]; x = E["TCH" + s][u]["ans"] == g; y = E["OWN" + s][u]["ans"] == g
        F += x and not y; Bk += y and not x
out.append(f"pooled sign test TCH vs OWN (same seed): TCH-only right {F}, OWN-only right {Bk}, p={sign_p(F, Bk):.3g} (descriptive)")
out.append(f"\nBASE {mb:.1f}; mean OWN {mo:.1f} (OWN−BASE {mo-mb:+.1f}); mean TCH {mt:.1f}")
out.append("VERDICTS (confirmatory):")
out.append(f"P1 mean TCH − mean OWN = {mt-mo:+.1f} (>= +3.0): {'PASS' if mt - mo >= 3.0 else 'FAIL'}")
out.append(f"P2 mean TCH − BASE = {mt-mb:+.1f} (>= +5.0): {'PASS' if mt - mb >= 5.0 else 'FAIL'}")
out.append(f"P3 mean TCH = {mt:.1f} (>= {OWN_MAJ8+2:.1f} = own MAJ8 + 2): {'PASS' if mt >= OWN_MAJ8 + 2 else 'FAIL'}")
if len(seeds) < 3: out.append(f"note: only {len(seeds)} paired seeds (time guard or invalid arm)")
print("\n".join(out))
