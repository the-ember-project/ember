"""m5-vote10 analysis: python experiments/m5-vote10/analyze_v10.py [gpu-output dir]. Also run analyze.py (mix7/mix7c/L2)."""
import gzip, json, math, os, sys
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output")
CAP, BAR = 1377, 83.2

def vote(c):  # identical to run.py: plurality, ties to the earliest
    s = {}
    for v in c:
        if v is None: continue
        k = round(v, 4); s[k] = s.get(k, 0) + 1
    return max(s, key=lambda k: s[k]) if s else None

def same(a, b): return a is not None and b is not None and abs(a - b) < 1e-6

def sign_p(f, b):
    n = f + b
    if n == 0: return 1.0
    k = min(f, b); p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)

def es_cost(voters):  # voters: list of (answer, ntok) in REVEAL order; lossless strict-lead stop
    c, used = {}, 0
    for j, (x, nt) in enumerate(voters):
        used += nt
        if x is not None: k = round(x, 4); c[k] = c.get(k, 0) + 1
        vals = sorted(c.values(), reverse=True) + [0, 0]
        if vals[0] > vals[1] + (len(voters) - j - 1): break
    return used

def load(arm):
    p = os.path.join(D, f"test_mix_{arm}.jsonl.gz")
    if not os.path.exists(p): return None
    rows = {}
    for l in gzip.open(p, "rt"):
        r = json.loads(l); rows[r["idx"]] = r
    g = {}
    for l in open(os.path.join(D, f"test_eval_{arm}.jsonl")):
        r = json.loads(l)
        if "idx" in r: g[r["idx"]] = r
    return rows, g

res = {}
for arm in ["S1p", "S2p", "SOUP", "BASE"]:
    name = arm
    if arm in ("S1p", "S2p"):
        pk = json.load(open(os.path.join(D, "picks.json")))[arm[:2]]["pick"]
        if pk in (None, "BASE"): print(arm, "pick", pk, "-> no trained arm"); continue
        name = pk
    L = load(name)
    if L is None: print(arm, "missing"); continue
    rows, g = L
    out = {}
    for cfg, kp in (("V10", 5), ("V13", 8)):
        ok, tok, lossless = {}, 0, 0
        for i, r in rows.items():
            gr = g[i]
            order = [(x, n) for x, n in zip(r["pal"][:kp], r["pal_ntok"][:kp])] + [(gr["pred"], gr["ntok"])] + list(zip(r["cot"], r["cot_ntok"]))
            full = vote([gr["pred"]] + r["cot"] + r["pal"][:kp])
            ok[i] = same(full, r["gold"]); tok += es_cost(order)
        out[cfg] = dict(ok=ok, acc=100 * sum(ok.values()) / len(ok), tok=tok / len(rows))
    out["mix7"] = dict(ok={i: bool(r["correct"]) for i, r in rows.items()}); out["mix7"]["acc"] = 100 * sum(out["mix7"]["ok"].values()) / len(rows)
    out["greedy"] = dict(ok={i: bool(g[i]["correct"]) for i in rows}); out["greedy"]["acc"] = 100 * sum(out["greedy"]["ok"].values()) / len(rows)
    out["exec"] = sum(x is not None for r in rows.values() for x in r["pal"]) / sum(len(r["pal"]) for r in rows.values())
    out["caphits"] = sum(g[i]["ntok"] >= 510 for i in rows)
    out["n"] = len(rows); res[arm] = out
    print(f"{arm:5s} ({name}) n={len(rows)} greedy {out['greedy']['acc']:.2f} caphits {out['caphits']} mix7 {out['mix7']['acc']:.2f} "
          f"V10 {out['V10']['acc']:.2f} ({out['V10']['tok']:.0f} tok ES) V13 {out['V13']['acc']:.2f} ({out['V13']['tok']:.0f} tok ES) exec {out['exec']:.3f}")

def cmp(a, ca, b, cb, thr):
    A, B = res[a][ca]["ok"], res[b][cb]["ok"]
    f = sum(A[i] and not B[i] for i in A); bk = sum(B[i] and not A[i] for i in A)
    d = 100 * (f - bk) / len(A); p = sign_p(f, bk)
    ok = d >= thr and p < .05
    print(f"  {a}.{ca} - {b}.{cb}: {d:+.2f} ({f}/{bk}, p={p:.3g}) thr +{thr} -> {'PASS' if ok else 'FAIL'}")
    return ok, d

seeds = [s for s in ("S1p", "S2p") if s in res]
if "BASE" in res: print("V BASE greedy 68-72:", 68 <= res["BASE"]["greedy"]["acc"] <= 72, "| exec>=.85:", {k: round(v["exec"], 3) for k, v in res.items()})
p1 = len(seeds) == 2 and all(res[s]["V10"]["acc"] >= BAR and res[s]["V10"]["tok"] <= CAP for s in seeds)
print("P1 (M5) both seeds V10 >= 83.2 at <= 1377 tok:", p1, {s: (round(res[s]["V10"]["acc"], 2), round(res[s]["V10"]["tok"])) for s in seeds})
print("P2 V10 - mix7 >= +1.5, p<.05:"); p2 = [cmp(s, "V10", s, "mix7", 1.5)[0] for s in seeds]; print("P2:", len(p2) == 2 and all(p2))
if "BASE" in res:
    print("P3 V10(Sp) - V10(BASE) >= +2.0, p<.05:"); p3 = [cmp(s, "V10", "BASE", "V10", 2.0)[0] for s in seeds]; print("P3:", len(p3) == 2 and all(p3))
d4 = [res[s]["V13"]["acc"] - res[s]["V10"]["acc"] for s in seeds]
print(f"P4 V13 - V10 mean {sum(d4)/max(1,len(d4)):+.2f} (thr +0.3) ->", len(d4) == 2 and sum(d4) / 2 >= 0.3, "| V13 tok", {s: round(res[s]["V13"]["tok"]) for s in seeds})
if "SOUP" in res and "BASE" in res: print("expl:"); cmp("SOUP", "V10", "BASE", "V10", 0)
