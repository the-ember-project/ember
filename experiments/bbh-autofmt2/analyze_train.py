"""bbh-autofmt2 analysis (#85; adapted from bbh-autofmt/analyze_train.py). Reads gpu-output/ (or argv[1]): eval_{ARM}.jsonl.gz, train_log_{ARM}.json."""
import glob, gzip, json, math, os, sys
H = os.path.dirname(os.path.abspath(__file__)); D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, "gpu-output")
PALB = {"tracking_shuffled_objects_five_objects", "tracking_shuffled_objects_three_objects", "multistep_arithmetic_two", "reasoning_about_colored_objects"}
COTB = {"boolean_expressions", "logical_deduction_three_objects", "logical_deduction_seven_objects", "date_understanding", "temporal_sequences",
        "disambiguation_qa", "movie_recommendation", "snarks"}
E = {}
for f in sorted(glob.glob(os.path.join(D, "eval_*.jsonl.gz"))):
    E[os.path.basename(f)[5:-9]] = {r["uid"]: r for r in map(json.loads, gzip.open(f, "rt"))}
arms = [a for a in ("BASE", "R1", "R2", "F1", "F2") if a in E]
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
Rm = m([mac(a) for a in arms if a[0] == "R"]); Fm = m([mac(a) for a in arms if a[0] == "F"]); B = mac("BASE")
print(f"\nBASE {B:.1f} (bbh-autofmt 44.3; validity ±3: {'OK' if abs(B - 44.3) <= 3 else 'FAIL'}); seeds:", {a: round(mac(a) - B, 1) for a in arms if a != "BASE"})
print(f"H1 R-BASE = {Rm - B:+.1f} (need >= +4.0): {'PASS' if Rm - B >= 4 else 'FAIL'}")
if Fm: print(f"H2 R-F = {Rm - Fm:+.1f} (need >= +2.0): {'PASS' if Rm - Fm >= 2 else 'FAIL'}  [F mean {Fm:.1f}]")
T4 = ["tracking_shuffled_objects_three_objects", "tracking_shuffled_objects_five_objects", "tracking_shuffled_objects_seven_objects", "reasoning_about_colored_objects"]
c4 = m([mac(a, code, T4) for a in arms if a[0] == "R"]); a4 = m([mac(a, acc, T4) for a in arms if a[0] == "R"]) - mac("BASE", acc, T4)
print(f"H3 T4 (tracking x3 + colored): R code share {c4:.0f}% (need >= 50; BASE {mac('BASE', code, T4):.0f}%), R-BASE acc {a4:+.1f} (need >= +8): {'PASS' if c4 >= 50 and a4 >= 8 else 'FAIL'}")
if Fm: print(f"H4 F-BASE = {Fm - B:+.1f} (need >= +2.2 = old D +0.2 + 2): {'PASS' if Fm - B >= 2.2 else 'FAIL'}")
for a in arms:
    if a != "BASE": print(f"  {a}: T4 code {mac(a, code, T4):.0f}% acc {mac(a, acc, T4):.1f} (BASE {mac('BASE', acc, T4):.1f}); all-task code {mac(a, code):.0f}% (BASE {mac('BASE', code):.0f}%)")
lg = os.path.join(D, "train_log_R1.json")
if os.path.exists(lg): print("R picks:", {k[5:][:20]: v for k, v in json.load(open(lg)).get("stats", {}).items() if k.startswith("pick_")})
