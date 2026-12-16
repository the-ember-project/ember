"""bbh-autofmt training analysis (#84). Reads gpu-output/ (or argv[1]): eval_{ARM}.jsonl.gz, train_log_{ARM}.json."""
import glob, gzip, json, math, os, sys
H = os.path.dirname(os.path.abspath(__file__)); D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, "gpu-output")
PALB = {"tracking_shuffled_objects_five_objects", "tracking_shuffled_objects_three_objects", "multistep_arithmetic_two", "reasoning_about_colored_objects"}
COTB = {"boolean_expressions", "logical_deduction_three_objects", "logical_deduction_seven_objects", "date_understanding", "temporal_sequences",
        "disambiguation_qa", "movie_recommendation", "snarks"}
E = {}
for f in sorted(glob.glob(os.path.join(D, "eval_*.jsonl.gz"))):
    E[os.path.basename(f)[5:-9]] = {r["uid"]: r for r in map(json.loads, gzip.open(f, "rt"))}
arms = [a for a in ("BASE", "D1", "D2", "S1", "S2") if a in E]
tasks = list(dict.fromkeys(r["task"] for r in E["BASE"].values()))
def acc(a, t): R = [r for r in E[a].values() if r["task"] == t]; return 100 * sum(r["ans"] == r["gold"] for r in R) / max(1, len(R))
def code(a, t): R = [r for r in E[a].values() if r["task"] == t]; return 100 * sum(r["fmt"] == "P" for r in R) / max(1, len(R))
mac = lambda a, f=acc, T=None: sum(f(a, t) for t in (T or tasks)) / max(1, len(T or tasks))
def sign_p(f, b):
    n = f + b; k = min(f, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
print("| task | " + " | ".join(f"{a} acc/code%" for a in arms) + " |")
for t in tasks: print(f"| {t[:28]} | " + " | ".join(f"{acc(a, t):.1f}/{code(a, t):.0f}" for a in arms) + " |")
print("macro:", {a: round(mac(a), 1) for a in arms})
for a in arms:
    R = list(E[a].values())
    unp = 100 * sum(r["ans"] is None for r in R) / len(R); cap = 100 * sum(r["ntok"] >= 1020 for r in R) / len(R)
    lg = os.path.join(D, f"train_log_{a}.json"); L = json.load(open(lg)) if os.path.exists(lg) else {}
    st = L.get("stats", {})
    fx = sum(r["ans"] == r["gold"] and E["BASE"][u]["ans"] != r["gold"] for u, r in E[a].items() if u in E["BASE"])
    bk = sum(r["ans"] != r["gold"] and E["BASE"][u]["ans"] == r["gold"] for u, r in E[a].items() if u in E["BASE"])
    print(f"{a}: macro {mac(a):.1f} unparsed {unp:.1f}% cap {cap:.1f}% | vs BASE fixed/broken {fx}/{bk} p={sign_p(fx, bk):.3g} | "
          f"pairs {st.get('pairs')} label_prec {st.get('label_prec')} chosen_code {st.get('chosen_code')} steps {L.get('steps')} last(dpo,nll,acc,margin) {L.get('last')}")
m = lambda xs: sum(xs) / max(1, len(xs))
Dm = m([mac(a) for a in arms if a[0] == "D"]); Sm = m([mac(a) for a in arms if a[0] == "S"]); B = mac("BASE")
print(f"\nBASE {B:.1f} (pilot 44.3; validity ±3: {'OK' if abs(B - 44.3) <= 3 else 'FAIL'})")
print(f"H1 D-BASE = {Dm - B:+.1f} (need >= +5.0): {'PASS' if Dm - B >= 5 else 'FAIL'}")
if Sm: print(f"H2 D-S = {Dm - Sm:+.1f} (need >= +2.0): {'PASS' if Dm - Sm >= 2 else 'FAIL'}  [S mean {Sm:.1f}]")
print(f"H3 D = {Dm:.1f} vs CV10 47.4: {'PASS' if Dm >= 47.4 else 'FAIL'}   (refs: HB 52.3, HG 56.3)")
Pt = [t for t in tasks if t in PALB]; Ct = [t for t in tasks if t in COTB]
dP = m([mac(a, code, Pt) for a in arms if a[0] == "D"]) - mac("BASE", code, Pt); dC = m([mac(a, code, Ct) for a in arms if a[0] == "D"]) - mac("BASE", code, Ct)
print(f"H4 code share D-BASE: PAL-better {dP:+.1f} (need >= +20), CoT-better {dC:+.1f} (need <= +5): {'PASS' if dP >= 20 and dC <= 5 else 'FAIL'}")
for a in arms:
    if a != "BASE": print(f"  {a}: code PAL-better {mac(a, code, Pt):.0f}% CoT-better {mac(a, code, Ct):.0f}% (BASE {mac('BASE', code, Pt):.0f}/{mac('BASE', code, Ct):.0f}); acc PAL-better {mac(a, acc, Pt):.1f} CoT-better {mac(a, acc, Ct):.1f} (BASE {mac('BASE', acc, Pt):.1f}/{mac('BASE', acc, Ct):.1f})")
