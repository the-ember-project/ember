"""m3-dpo-ckpt analysis: E1-E6 from gpu-output/{mon_,test_}eval_<arm>.jsonl. Usage: analyze.py [gpu-output dir]"""
import json, os, glob, sys
from math import comb
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output")
def bt(f, b):
    n = f + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(f, b) + 1)) / 2 ** n)
def load(tag, arm):
    p = os.path.join(D, f"{tag}eval_{arm}.jsonl")
    return {r["idx"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else None
def spear(x, y):
    def rk(v): o = sorted(range(len(v)), key=lambda i: v[i]); r = [0] * len(v); [r.__setitem__(i, k) for k, i in enumerate(o)]; return r
    rx, ry = rk(x), rk(y); n = len(x)
    return 1 - 6 * sum((a - b) ** 2 for a, b in zip(rx, ry)) / (n * (n * n - 1)) if n > 2 else float("nan")
logs = {}
for p in glob.glob(os.path.join(D, "train_log_*.json")): logs.update(json.load(open(p)))
TB, MB = load("test_", "BASE"), load("mon_", "BASE")
def stats(T, M):
    s = dict(test=100 * sum(r["correct"] for r in T.values()) / len(T) if T else None,
             hits=sum(r["ntok"] >= 510 for r in T.values()) if T else None,
             tok=sum(r["ntok"] for r in T.values()) / len(T) if T else None,
             parsed=100 * sum(r["pred"] is not None for r in T.values()) / len(T) if T else None)
    if M:
        lab = [r for r in M.values() if r["vote"] is not None]
        s.update(mon_vote=100 * sum(r["vote_correct"] for r in lab) / len(lab), n_lab=len(lab),
                 mon_gold=100 * sum(r["correct"] for r in M.values()) / len(M), mon_hits=sum(r["ntok"] >= 510 for r in M.values()))
    if T and TB:
        f = sum(T[i]["correct"] and not TB[i]["correct"] for i in T); b = sum(TB[i]["correct"] and not T[i]["correct"] for i in T)
        s.update(d=100 * (f - b) / len(T), f=f, b=b, p=bt(f, b))
    return s
base = stats(TB, MB); print(f"BASE test {base['test']:.2f} hits {base['hits']} parsed {base['parsed']:.1f} | monitor vote-agree "
                            f"{base.get('mon_vote', 0):.2f} (n_lab {base.get('n_lab')}) gold {base.get('mon_gold', 0):.2f} hits {base.get('mon_hits')}")
ok = {k: [] for k in ("E1", "E2", "E3", "E4", "E5", "E6")}
for seed in ("P1", "P2"):
    lg = logs.get(seed, {}); total = lg.get("steps")
    names = sorted({os.path.basename(p)[len("test_eval_"):-6] for p in glob.glob(os.path.join(D, f"test_eval_{seed}_s*.jsonl"))},
                   key=lambda x: int(x.split("_s")[1]))
    if os.path.exists(os.path.join(D, f"test_eval_{seed}.jsonl")): names.append(seed)
    if not names: print(seed, "missing"); continue
    rows = [("BASE", 0, base)] + [(n, int(n.split("_s")[1]) if "_s" in n else total, stats(load("test_", n), load("mon_", n))) for n in names]
    print(f"\n{seed}: steps {total} final margin {lg.get('last', [None] * 4)[3]} ckpt margins {lg.get('ckpt_margin')}")
    for n, st, s in rows:
        print(f"  {n:9s} step {st}  test {s['test']:.2f} {'' if n == 'BASE' else '%+.2f (%d/%d p=%.2g)' % (s['d'], s['f'], s['b'], s['p'])} "
              f"hits {s['hits']} tok {s['tok']:.0f} | mon vote {s.get('mon_vote', float('nan')):.2f} gold {s.get('mon_gold', float('nan')):.2f} hits {s.get('mon_hits')}")
    ck = rows[1:]; fin = rows[-1] if rows[-1][0] == seed else None
    if fin: ok["E1"].append(fin[2]["d"] <= -3); print(f"  E1 final {fin[2]['d']:+.2f} <= -3: {fin[2]['d'] <= -3}")
    best = max(ck, key=lambda r: r[2]["test"]); ok["E2"].append(best[2]["d"] >= 3)
    print(f"  E2 oracle {best[0]} {best[2]['d']:+.2f} >= +3: {best[2]['d'] >= 3}")
    cand = [r for r in rows if "mon_vote" in r[2]]
    A = max(cand, key=lambda r: (r[2]["mon_vote"], -r[1]))
    dA = A[2].get("d", 0.0); pA = A[2].get("p", 1.0)
    ok["E3"].append(dA >= 2 and pA < .05); ok["E4"].append(best[2]["test"] - A[2]["test"] <= 1.0); ok["E5"].append(A[2]["hits"] <= 60)
    print(f"  Rule A pick {A[0]}: {dA:+.2f} p={pA:.2g} hits {A[2]['hits']} | E3 {dA >= 2 and pA < .05} E4 gap {best[2]['test'] - A[2]['test']:.2f} "
          f"{best[2]['test'] - A[2]['test'] <= 1.0} E5 {A[2]['hits'] <= 60}")
    thr = 2 * base.get("mon_hits", 0) + 5; okB = [r for r in cand[1:] if r[2]["mon_hits"] <= thr and r[0] != "BASE"]
    # Rule B = the last checkpoint (in step order) before the first one that exceeds the threshold
    Bp = None
    for r in cand[1:]:
        if r[2]["mon_hits"] > thr: break
        Bp = r
    if Bp is None: Bp = rows[0]
    dB, pB = Bp[2].get("d", 0.0), Bp[2].get("p", 1.0); ok["E6"].append(dB >= 2 and pB < .05)
    print(f"  Rule B (mon hits <= {thr}) pick {Bp[0]}: {dB:+.2f} p={pB:.2g} E6 {dB >= 2 and pB < .05}")
    if len(cand) > 3:
        print(f"  expl: Spearman(test, mon vote) {spear([r[2]['test'] for r in cand], [r[2]['mon_vote'] for r in cand]):.2f}; "
              f"(test, mon gold) {spear([r[2]['test'] for r in cand], [r[2]['mon_gold'] for r in cand]):.2f}")
print("\nSUMMARY", {k: ("PASS" if v and all(v) else "FAIL" if v else "n/a") + f" {v}" for k, v in ok.items()})
