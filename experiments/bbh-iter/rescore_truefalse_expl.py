"""Exploratory (#73): parse_pal leaves Python booleans ("True"/"False") unmatched on colored_objects yes/no questions.
Rescore held-out greedy arms with True->yes, False->no option mapping. Vote arms store only parsed answers, so are NOT rescored."""
import json, re, sys, glob, os
sys.argv = ["x"]; sys.path.insert(0, os.path.dirname(__file__))
import run as R
import pandas as pd
from huggingface_hub import hf_hub_download
t = "reasoning_about_colored_objects"
d = pd.read_parquet(hf_hub_download("lukaemon/bbh", f"{t}/test-00000-of-00001.parquet", repo_type="dataset"))
def p2(q, out):
    a = R.parse_pal(q, out, t)
    if a is None and out:
        last = out.strip().splitlines()[-1].strip().lower()
        w = {"true": "yes", "false": "no"}.get(last)
        if w:
            hit = [L for L, tx in R.options(q) if tx.lower().strip(".") == w]
            if len(hit) == 1: a = f"({hit[0]})"
    return a
D = os.path.dirname(os.path.abspath(__file__)) + "/gpu-output/"
res = {}
for arm in ["BASE_P0", "F1R1", "F1R2", "F1L", "F2R1", "F2R2", "F2L"]:
    rows = [r for r in map(json.loads, open(D + f"eval_{arm}.jsonl")) if r["split"] == "held" and r["task"] == t]
    new = {r["uid"]: p2(d.iloc[int(r["uid"].split(":")[1])]["input"], r["out"]) for r in rows}
    old = sum(r["pal"] == r["gold"] for r in rows); nw = sum(new[r["uid"]] == r["gold"] for r in rows)
    res[arm] = {r["uid"]: new[r["uid"]] == r["gold"] for r in rows}
    print(f"{arm}: {100*old/len(rows):.1f} -> {100*nw/len(rows):.1f}  unmatched {sum(r['pal'] is None for r in rows)} -> {sum(v is None for v in new.values())}  n={len(rows)}")
def cmp(a, b):
    f = sum(res[a][u] and not res[b][u] for u in res[a]); bk = sum(res[b][u] and not res[a][u] for u in res[a])
    print(f"  {a} vs {b}: {100*(f-bk)/len(res[a]):+.1f} ({f}/{bk}, p={R.sign_p(f, bk):.3g})")
for c in ["F1", "F2"]:
    cmp(c+"R1", "BASE_P0"); cmp(c+"R2", c+"R1"); cmp(c+"R2", c+"L")
for c in ["F1", "F2"]:
    v = {r["uid"]: r["pal"] == r["gold"] for r in map(json.loads, open(D + f"eval_{c}VOTE1.jsonl"))}
    print(f"  {c}R2 rescored {100*sum(res[c+'R2'].values())/125:.1f} vs {c}VOTE1 (unrescored) {100*sum(v.values())/125:.1f}")
