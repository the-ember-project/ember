"""Exploratory (#101): lenient CoT parser fallback, applied identically to 1.5B and 3B CoT outputs.
Chain: <answer> tags -> last \\boxed{} -> short whole text -> last **bold** in final 400 chars -> 'answer is X' -> None.
Greedy outputs only keep the last 1500 chars of text; samples keep no text, so lenient only applies to greedy."""
import re, gzip, json, sys
from collections import defaultdict
sys.path.insert(0, "."); import pilot

def boxed(t):
    i = t.rfind("\\boxed{")
    if i < 0: return None
    j = i + 7; d = 1; s = j
    while j < len(t) and d:
        d += {"{": 1, "}": -1}.get(t[j], 0); j += 1
    return t[s:j - 1] if d == 0 else None

def clean(a):
    if a is None: return None
    a = re.sub(r"\\text\{([^}]*)\}", r"\1", a)
    a = re.sub(r"\\d?frac\{([^}]*)\}\{([^}]*)\}", r"\1/\2", a)
    a = a.replace("\\,", "").replace("$", "").strip().strip("*").strip()
    return a or None

def lenient(t):
    if not t: return None
    a = pilot.parse_cot(t)
    if a: return a
    b = boxed(t)
    if b: return clean(b)
    s = t.strip()
    if len(s) <= 80 and s.count("\n") <= 1: return clean(s)
    m = re.findall(r"\*\*([^*\n]{1,120})\*\*", s[-400:])
    if m: return clean(m[-1])
    m = re.findall(r"answer is[:\s]+([^\n]{1,120}?)\.?\s*$", s, re.I | re.M)
    if m: return clean(m[-1])
    return None

if __name__ == "__main__":
    R = {f: {r["uid"]: r for r in map(json.loads, gzip.open(f"gpu-output/out/{f}.jsonl.gz", "rt"))} for f in ["sCg", "sPg", "bCg", "bPg"]}
    rows = []; tot = defaultdict(float); cats = list(dict.fromkeys(r["cat"] for r in R["sCg"].values()))
    print("task           sC  sCL sCLunp  sP | bC  bCL bCLunp bP | sP-bCL  sP-sCL")
    for c in cats:
        u = [k for k, r in R["sCg"].items() if r["cat"] == c]
        v = {}
        for f in ["sCg", "bCg"]:
            v[f] = 100 * sum(pilot.correct(k, R[f][k]["ans"][0]) for k in u) / len(u)
            L = [lenient(R[f][k]["text"]) for k in u]
            v[f + "L"] = 100 * sum(pilot.correct(k, a) for k, a in zip(u, L)) / len(u)
            v[f + "Lu"] = 100 * sum(a is None for a in L) / len(u)
        for f in ["sPg", "bPg"]: v[f] = 100 * sum(pilot.correct(k, R[f][k]["ans"][0]) for k in u) / len(u)
        for k2, x in v.items(): tot[k2] += x / len(cats)
        rows.append((c, v))
    rows.append(("MACRO", tot))
    for c, v in rows:
        print(f"{c[:13]:13s} {v['sCg']:5.1f} {v['sCgL']:5.1f} {v['sCgLu']:4.0f} {v['sPg']:5.1f} | {v['bCg']:5.1f} {v['bCgL']:5.1f} {v['bCgLu']:4.0f} {v['bPg']:5.1f} | {v['sPg']-v['bCgL']:+6.1f} {v['sPg']-v['sCgL']:+6.1f}")
