"""Scorer audit (issue #14 suggestion): does the strict last-number extractor under-count BASE vs trained arms?
Lenient extractor L: '####' if present; else last \\boxed{}; else the first number in the final conclusion
segment (after the last 'Therefore'/'Thus'/'So,'/'answer is'); else last number."""
import json, re, sys, gzip
from huggingface_hub import hf_hub_download
import pandas as pd
df = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset"))
gold = [float(a.split("####")[-1].replace(",", "")) for a in df.answer]
NUM = r"-?\d[\d,]*\.?\d*"
def f(s):
    try: return float(s.replace(",", "").rstrip("."))
    except Exception: return None
def lenient(t):
    m = re.findall(r"####\s*\$?(" + NUM + ")", t)
    if m: return f(m[-1]), "hash"
    b = re.findall(r"\\boxed\{\s*\\?\$?(" + NUM + ")", t)
    if b: return f(b[-1]), "boxed"
    cut = max(t.rfind(k) for k in ["Therefore", "Thus", "So,", "So the", "answer is", "In total"])
    seg = t[cut:] if cut >= 0 else t[-200:]
    seg = re.sub(r"\\\(|\\\)|\\text\{[^}]*\}", " ", seg)
    n = re.findall(NUM, seg)
    if n: return f(n[0]), "concl"
    n = re.findall(NUM, t)
    return (f(n[-1]) if n else None), "last"
def run(path):
    rows = [json.loads(l) for l in open(path)]
    strict = sum(r["correct"] for r in rows)
    out = []
    for r in rows:
        v, how = lenient(r["tail"])
        ok = v is not None and abs(v - gold[r["idx"]]) < 1e-6
        out.append((r["idx"], r["correct"], ok, how, "####" in r["tail"]))
    return rows, out
if __name__ == "__main__":
    res = {}
    for p in sys.argv[1:]:
        rows, out = run(p)
        n = len(out); s = sum(o[1] for o in out); l = sum(o[2] for o in out)
        hashrate = sum(o[4] for o in out) / n
        res[p] = {o[0]: (o[1], o[2]) for o in out}
        print(f"{p.split('/')[-1]:28s} n={n} strict={100*s/n:.2f} lenient={100*l/n:.2f} "
              f"gain(L-S)={100*(l-s)/n:+.2f} fixed={sum(o[2] and not o[1] for o in out)} "
              f"lost={sum(o[1] and not o[2] for o in out)} hash%={100*hashrate:.1f}")
