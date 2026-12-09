"""Analyse bbh-palnew: python analyze.py [outdir]. Per task: BASE vs 2 seeds, held-out greedy PAL, sign test, validity, screen."""
import json, math, os, sys
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output")
ABBR = {"W": "web_of_lies", "D": "dyck_languages", "O": "object_counting", "G": "geometric_shapes"}
CHANCE = {"web_of_lies": 0.5, "geometric_shapes": 1 / 11, "dyck_languages": 0.0, "object_counting": 0.0}
def sign_p(f, b):
    n = f + b
    if n == 0: return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(f, b) + 1)) / 2 ** n)
def load(arm):
    p = os.path.join(D, f"eval_{arm}.jsonl")
    return {r["uid"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else None
B = load("BASE"); GS = json.load(open(os.path.join(D, "gen_stats.json"))) if os.path.exists(os.path.join(D, "gen_stats.json")) else {}
acc = lambda R, s: 100 * sum(R[u]["pal"] == R[u]["gold"] for u in s) / max(1, len(s))
unm = lambda R, s: 100 * sum(R[u]["pal"] is None for u in s) / max(1, len(s))
cap = lambda R, s: 100 * sum(R[u]["ntok"] >= 510 for u in s) / max(1, len(s))
H1, H2 = [], {}
for ab, t in ABBR.items():
    g = GS.get(t, {}); scr = (g.get("pal_greedy", 0) >= CHANCE[t] + 0.10 and g.get("label_prec", 0) >= 0.8 and g.get("label_cov", 0) >= 0.2) if g else None
    for split in ("held", "train"):
        sel = [u for u, r in B.items() if r["task"] == t and r["split"] == split]
        if split == "held":
            print(f"\n=== {t} [screen {'PASS' if scr else 'FAIL' if scr is not None else '?'}: greedy {g.get('pal_greedy', 0):.2f}, "
                  f"prec {g.get('label_prec', 0):.2f}, cov {g.get('label_cov', 0):.2f}, sample {g.get('pal_sample', 0):.2f}]")
        print(f"  {split} n={len(sel)}: BASE {acc(B, sel):.1f} unmatched {unm(B, sel):.1f}% cap {cap(B, sel):.1f}%")
        gains = []
        for k in (1, 2):
            R = load(f"{ab}{k}")
            if not R: print(f"  {ab}{k}: missing"); continue
            fx = [u for u in sel if R[u]["pal"] == R[u]["gold"] and B[u]["pal"] != B[u]["gold"]]
            br = [u for u in sel if R[u]["pal"] != R[u]["gold"] and B[u]["pal"] == B[u]["gold"]]
            d = acc(R, sel) - acc(B, sel); p = sign_p(len(fx), len(br)); gains.append(d)
            tl = os.path.join(D, f"train_log_{ab}{k}.json"); L = json.load(open(tl)) if os.path.exists(tl) else {}
            valid = cap(R, sel) <= cap(B, sel) + 5
            print(f"  {ab}{k}: {acc(R, sel):.1f} ({d:+.1f}, {len(fx)}/{len(br)}, p={p:.3g}) unmatched {unm(R, sel):.1f}% cap {cap(R, sel):.1f}% "
                  f"{'valid' if valid else 'INVALID'} | pairs {L.get('stats', {}).get('pairs')} steps {L.get('steps')} final margin {L.get('last', [0]*4)[3]}")
            if split == "held": H1.append((t, k, d >= 10 and p < .05 and valid))
        if split == "held" and gains and scr is not None: H2[t] = (scr, sum(gains) / len(gains))
print("\nH1 (some task >=+10, p<.05, both seeds):", "PASS" if any(all(x[2] for x in H1 if x[0] == t) and sum(x[0] == t for x in H1) == 2 for t in ABBR.values()) else "FAIL")
sides = {s for s, _ in H2.values()}
print("H2 per task (screen, mean gain):", {t: (s, round(g, 2)) for t, (s, g) in H2.items()})
print("H2:", "UNTESTABLE (all tasks same screen side)" if len(sides) < 2 else
      "PASS" if all((g >= 5) == s for s, g in H2.values()) else "FAIL")
