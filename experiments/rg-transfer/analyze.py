"""rg-transfer analysis: python experiments/rg-transfer/analyze.py [outdir] > results.txt
BBH macro over 22 tasks (all items; also held-half only), GSM8K accuracy, unparsed %, paired fixed/broken vs BASE + sign test,
gain on items BASE parsed. Verdicts T1-T3 as pre-registered in README."""
import gzip, json, math, os, sys
from collections import defaultdict
d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output", "out")
ARMS = ["BASE", "VERA", "VERB", "LFA", "LFB"]

def sign_p(f, b):
    n = f + b
    if n == 0: return 1.0
    k = min(f, b); return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)

R = {}
for a in ARMS:
    p = os.path.join(d, f"evalx_{a}.jsonl.gz")
    if not os.path.exists(p): print("missing", a); continue
    R[a] = {}
    for l in gzip.open(p, "rt"):
        try:
            r = json.loads(l); R[a][r["uid"]] = r
        except Exception: pass
if "BASE" not in R: sys.exit("no BASE")

def stats(rows, held=False):
    rows = [r for r in rows if not held or r["bench"] == "gsm" or r["uid"].endswith(":held")]
    bt = defaultdict(list)
    for r in rows:
        if r["bench"] == "bbh": bt[r["task"]].append(bool(r["ok"]))
    bbh = 100 * sum(sum(v) / len(v) for v in bt.values()) / max(1, len(bt))
    g = [bool(r["ok"]) for r in rows if r["bench"] == "gsm"]
    un = {b: 100 * sum(r["ans"] is None for r in rows if r["bench"] == b) / max(1, sum(r["bench"] == b for r in rows)) for b in ("bbh", "gsm")}
    return bbh, 100 * sum(g) / max(1, len(g)), un, len(bt), len(g)

S = {}
print(f"{'arm':6} {'BBH22':>6} {'BBHheld':>7} {'GSM':>6} {'unpBBH':>6} {'unpGSM':>6} ntask ngsm")
for a in R:
    b, g, un, nt, ng = stats(R[a].values()); bh = stats(R[a].values(), True)[0]; S[a] = (b, g)
    print(f"{a:6} {b:6.1f} {bh:7.1f} {g:6.1f} {un['bbh']:6.1f} {un['gsm']:6.1f} {nt} {ng}")

B = R["BASE"]
print("\nPaired vs BASE (fixed/broken, sign p; gain on BASE-parsed items = accuracy change restricted to items BASE parsed)")
for a in R:
    if a == "BASE": continue
    for bench in ("bbh", "gsm"):
        U = [u for u in B if B[u]["bench"] == bench and u in R[a]]
        f = sum(R[a][u]["ok"] and not B[u]["ok"] for u in U); br = sum(B[u]["ok"] and not R[a][u]["ok"] for u in U)
        P = [u for u in U if B[u]["ans"] is not None]
        gp = 100 * (sum(R[a][u]["ok"] for u in P) - sum(B[u]["ok"] for u in P)) / max(1, len(U))
        print(f"  {a} {bench}: fixed {f} broken {br} p={sign_p(f, br):.4f}; micro gain {100*(f-br)/max(1,len(U)):+.1f}, of which on BASE-parsed items {gp:+.1f}")

print("\nPer-task BBH (all items)")
tasks = sorted({r["task"] for r in B.values() if r["bench"] == "bbh"})
print("task".ljust(28) + "".join(f"{a:>6}" for a in R))
for t in tasks:
    row = []
    for a in R:
        v = [r["ok"] for r in R[a].values() if r["task"] == t]; row.append(100 * sum(v) / max(1, len(v)))
    print(t[:27].ljust(28) + "".join(f"{x:6.1f}" for x in row))

def verdicts():
    V = [a for a in ("VERA", "VERB") if a in S]
    if len(V) < 2: print("\nT1-T3 not scorable: missing VER arm(s)", V); return
    bb, gb = S["BASE"]
    db = sum(S[a][0] for a in V) / 2 - bb; dg = sum(S[a][1] for a in V) / 2 - gb
    print(f"\nT1 BBH: mean VER {db:+.1f} macro vs BASE (bar >= +2.0, each seed > BASE: {[round(S[a][0]-bb,1) for a in V]}) -> "
          f"{'PASS' if db >= 2 and all(S[a][0] > bb for a in V) else 'FAIL'}")
    print(f"T2 GSM8K: mean VER {dg:+.1f} vs BASE (bar >= +2.0) -> {'PASS' if dg >= 2 else 'FAIL'}")
    worst = min(min(S[a][0] - bb, S[a][1] - gb) for a in V)
    print(f"T3 no harm: worst VER seed change {worst:+.1f} (bar >= -2.0 on both benchmarks) -> {'PASS' if worst >= -2 else 'FAIL'}")
    L = [a for a in ("LFA", "LFB") if a in S]
    if L: print(f"LF (exploratory, {L}): BBH {sum(S[a][0] for a in L)/len(L)-bb:+.1f}, GSM {sum(S[a][1] for a in L)/len(L)-gb:+.1f}")
verdicts()
for a in ARMS:
    p = os.path.join(d, f"train_log_{a}.json")
    if os.path.exists(p):
        try:
            j = json.load(open(p)); print(f"train_log_{a}: last {j['log'][-1] if isinstance(j, dict) and 'log' in j else str(j)[-120:]}")
        except Exception as e: print("train_log", a, "unreadable", e)
