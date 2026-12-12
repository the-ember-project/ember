"""Exploratory (#76): parser-gap rescoring + label-free strategy-bimodality detector on BASE PAL samples.
Usage: python detector_expl.py > detector_expl.txt
For each task: strict stats (run.py parser), v2 stats (extra mappings for unmatched outputs), then for each binary program
feature f (share 10-90% of samples): oracle sample accuracy of f=1 / f=0 groups vs the item vote, and two label-free signals:
  cons  = within-group same-item pairwise answer agreement (consistency), and
  vagr  = agreement with the item's vote over all 8 samples.
Score (label-free) = max over feature sides with share>=0.1 of (cons_side - cons_other) * share_side**0.5 ... reported raw too.
"""
import gzip, json, re, glob, os, itertools, collections, sys
sys.path.insert(0, os.path.dirname(__file__))
D = os.path.join(os.path.dirname(__file__), "gpu-output")

def options(q): return re.findall(r"^\(([A-R])\)\s*(.+?)\s*$", q, re.M)

def to24(s):
    m = re.fullmatch(r"(\d{1,2})\s*(am|pm)", s.strip().lower())
    if not m: return None
    h = int(m.group(1)) % 12 + (12 if m.group(2) == "pm" else 0)
    return h

def parse_v2(q, out, task, old):
    """Extra mappings applied only where the strict parser returned None. Total (never raises)."""
    if old is not None: return old
    try:
        if not out or not out.strip(): return None
        last = out.strip().splitlines()[-1].strip().strip(".'\"")
        opts = options(q)
        if task == "web_of_lies":
            l = last.lower()
            if re.search(r"tells the truth$", l): return "Yes"
            if re.search(r"\blies$", l): return "No"
            return None
        if task == "date_understanding":
            m = re.search(r"(\d{1,2})/(\d{1,2})/(\d{4})", last)
            if m:
                s = f"{int(m.group(1)):02d}/{int(m.group(2)):02d}/{m.group(3)}"
                hit = [L for L, t in opts if t.strip() == s]
                if len(hit) == 1: return f"({hit[0]})"
            return None
        if task == "temporal_sequences":
            m = re.search(r"(\d{1,2}):00\s*(?:to|-)\s*(\d{1,2}):00", last)
            if m:
                a, b = int(m.group(1)), int(m.group(2))
                for L, t in opts:
                    mm = re.fullmatch(r"(\S+)\s+to\s+(\S+)", t.strip())
                    if mm and to24(mm.group(1)) == a and to24(mm.group(2)) == b: return f"({L})"
            return None
        # numeric options (penguins etc.): last number in the line
        if opts and all(re.fullmatch(r"-?\d+", t.strip()) for _, t in opts):
            n = re.findall(r"-?\d+", last)
            if n:
                hit = [L for L, t in opts if t.strip() == n[-1]]
                if len(hit) == 1: return f"({hit[0]})"
            return None
        # "Eve's ball color: white" -> option whose words all appear, unique; or option's first word after a colon
        if ":" in last:
            tail = last.split(":")[-1].strip().lower()
            hit = [L for L, t in opts if tail and (tail == t.lower().split()[0] or tail in t.lower())]
            if len(hit) == 1: return f"({hit[0]})"
        return None
    except Exception:
        return None

def code(t):
    m = re.search(r"```(?:python)?\n(.*?)(```|$)", t, re.S)
    return m.group(1) if m else t

FEATS = {
    "swap":     lambda c: bool(re.search(r"^\s*([\w\[\]'\".]+)\s*,\s*([\w\[\]'\".]+)\s*=\s*\2\s*,\s*\1\s*(#.*)?$", c, re.M)),
    "dict":     lambda c: bool(re.search(r"=\s*\{|dict\(", c)),
    "list":     lambda c: bool(re.search(r"=\s*\[", c)),
    "loop":     lambda c: bool(re.search(r"^\s*(for|while)\b", c, re.M)),
    "cond":     lambda c: bool(re.search(r"^\s*if\b", c, re.M)),
    "func":     lambda c: bool(re.search(r"^\s*def\b", c, re.M)),
    "import":   lambda c: bool(re.search(r"^\s*(import|from)\b", c, re.M)),
    "printlit": lambda c: bool(re.search(r"print\(\s*(f?['\"])", c)),
    "manyprint": lambda c: len(re.findall(r"print\(", c)) >= 3,
}

def vote(ans):
    a = [x for x in ans if x is not None]
    if not a: return None
    c = collections.Counter(a).most_common()
    return c[0][0]

def pair_agree(groups):
    """groups: list of per-item answer lists; mean over items with >=2 answers of pairwise agreement (None never agrees)."""
    vals = []
    for a in groups:
        if len(a) < 2: continue
        pr = list(itertools.combinations(a, 2))
        vals.append(sum(x is not None and x == y for x, y in pr) / len(pr))
    return (sum(vals) / len(vals), len(vals)) if vals else (float("nan"), 0)

def main():
    summary = {}
    for f in sorted(glob.glob(os.path.join(D, "gen_*.jsonl.gz"))):
        task = os.path.basename(f)[4:-9]
        R = [json.loads(l) for l in gzip.open(f)]
        # sample 0 = greedy, 1..8 = T=0.8 samples
        P = [[parse_v2(r["q"], o, task, p) for p, o in zip(r["pal"], r["outs"])] for r in R]
        n = len(R)
        g_s = sum(r["pal"][0] == r["gold"] for r in R) / n
        g_2 = sum(p[0] == r["gold"] for p, r in zip(P, R)) / n
        v_s = sum(vote(r["pal"][1:]) == r["gold"] for r in R) / n
        v_2 = sum(vote(p[1:]) == r["gold"] for p, r in zip(P, R)) / n
        um_s = sum(x is None for r in R for x in r["pal"]) / (9 * n)
        um_2 = sum(x is None for p in P for x in p) / (9 * n)
        nopt = len(options(R[0]["q"])) or 2
        print(f"\n== {task} n={n} chance~{100/nopt:.0f} | strict greedy {100*g_s:.1f} vote {100*v_s:.1f} unm {100*um_s:.1f} | v2 greedy {100*g_2:.1f} vote {100*v_2:.1f} unm {100*um_2:.1f}")
        S = [(i, j) for i in range(n) for j in range(1, 9)]
        feats = {k: [[fn(code(R[i]["texts"][j])) for j in range(9)] for i in range(n)] for k, fn in FEATS.items()}
        acc_all = sum(P[i][j] == R[i]["gold"] for i, j in S) / len(S)
        votes = [vote(p[1:]) for p in P]
        best = None
        print(f"   sample acc {100*acc_all:.1f}; feature: share | acc f=1 / f=0 | cons f=1 / f=0 | vote-agree f=1 / f=0")
        for k in FEATS:
            on = [(i, j) for i, j in S if feats[k][i][j]]
            off = [(i, j) for i, j in S if not feats[k][i][j]]
            sh = len(on) / len(S)
            if not (0.1 <= sh <= 0.9): continue
            acc = lambda G: sum(P[i][j] == R[i]["gold"] for i, j in G) / len(G)
            va = lambda G: sum(P[i][j] is not None and P[i][j] == votes[i] for i, j in G) / len(G)
            c_on = pair_agree([[P[i][j] for j in range(1, 9) if feats[k][i][j]] for i in range(n)])[0]
            c_off = pair_agree([[P[i][j] for j in range(1, 9) if not feats[k][i][j]] for i in range(n)])[0]
            a1, a0 = acc(on), acc(off)
            print(f"   {k:9s} {sh:.2f} | {100*a1:5.1f} / {100*a0:5.1f} | {100*c_on:5.1f} / {100*c_off:5.1f} | {100*va(on):5.1f} / {100*va(off):5.1f}")
            for side, a, sh_, cs, co in ((k + "=1", a1, sh, c_on, c_off), (k + "=0", a0, 1 - sh, c_off, c_on)):
                row = dict(feat=side, share=sh_, acc=a, acc_minus_vote=a - v_2, cons_gap=cs - co, cons=cs)
                if sh_ <= 0.6 and (best is None or row["cons_gap"] > best["cons_gap"]): best = row
        summary[task] = dict(n=n, greedy_strict=g_s, vote_strict=v_s, greedy_v2=g_2, vote_v2=v_2, unm_strict=um_s,
                             unm_v2=um_2, sample_acc=acc_all, best_minority_by_cons=best)
        if best:
            print(f"   label-free pick (minority side, max consistency gap): {best['feat']} share {best['share']:.2f} cons_gap "
                  f"{100*best['cons_gap']:+.1f} | oracle: its sample acc {100*best['acc']:.1f} vs vote {100*v_2:.1f} ({100*best['acc_minus_vote']:+.1f})")
    json.dump(summary, open(os.path.join(os.path.dirname(__file__), "detector_expl.json"), "w"), indent=1)


def strat_stats(task, feat, side=True):
    """Exploratory extra: per strategy side, matched rate, precision among matched, and strategy-only vote accuracy."""
    f = os.path.join(D, f"gen_{task}.jsonl.gz")
    R = [json.loads(l) for l in gzip.open(f)]
    P = [[parse_v2(r["q"], o, task, p) for p, o in zip(r["pal"], r["outs"])] for r in R]
    fn = FEATS[feat]
    on = [[j for j in range(1, 9) if fn(code(R[i]["texts"][j])) == side] for i in range(len(R))]
    G = [(i, j) for i in range(len(R)) for j in on[i]]
    m = [(i, j) for i, j in G if P[i][j] is not None]
    prec = sum(P[i][j] == R[i]["gold"] for i, j in m) / max(1, len(m))
    cov = sum(1 for i in range(len(R)) if any(P[i][j] is not None for j in on[i]))
    sv = sum(vote([P[i][j] for j in on[i]]) == R[i]["gold"] for i in range(len(R)))
    # label precision of full vote where top answer has >=3 of 8 votes
    lp = [(vote(P[i][1:]) == R[i]["gold"]) for i in range(len(R))
          if vote(P[i][1:]) and collections.Counter(x for x in P[i][1:] if x).most_common(1)[0][1] >= 3]
    print(f"   {task} {feat}={int(side)}: matched {len(m)/max(1,len(G)):.2f} prec|matched {prec:.2f} items covered {cov}/{len(R)} "
          f"strategy-vote acc {100*sv/len(R):.1f} | full-vote label prec (top>=3) {sum(lp)/max(1,len(lp)):.2f} on {len(lp)} items")

if len(sys.argv) > 1 and sys.argv[1] == "strat":
    for t, ft in (("tracking_shuffled_objects_five_objects", "swap"), ("date_understanding", "import"),
                  ("object_counting", "list"), ("logical_deduction_three_objects", "manyprint"), ("navigate", "cond"),
                  ("reasoning_about_colored_objects", "list"), ("web_of_lies", "cond")):
        strat_stats(t, ft, True); strat_stats(t, ft, False)

if __name__ == "__main__" and len(sys.argv) == 1:
    main()
