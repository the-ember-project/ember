"""mmlupro-pilot (#99, exploratory, Modal L4): does the BBH recipe's raw material exist on MMLU-Pro?
Per category (14), on 40 test items (Random(1234) shuffle, first 40 = pilot slice; later confirmatory work uses index >=200):
Qwen2.5-1.5B CoT greedy + 4 samples, PAL greedy + 4 samples; Qwen2.5-3B CoT greedy + PAL greedy.
Each model runs in its own subprocess (vLLM). FAKE=1: CPU logic test with canned outputs."""
import gzip, json, math, os, random, re, subprocess, sys, tempfile, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
FAKE = bool(os.environ.get("FAKE"))
OUT = os.path.join(HERE, "out") if not FAKE else "/tmp/mp_fake"
N_PER = int(os.environ.get("N_PER", "40"))
SEED = 9911
L = "ABCDEFGHIJ"
COT = "Think step by step. End with a line of the form 'So the answer is X.' where X is the option letter in parentheses, e.g. (A)."
PAL = ("Write a short Python program that computes the answer to the question (use Python for any calculation), then prints "
       "only the final answer: print the text of the correct option (not the letter). Output only the code in one ```python block.")

def load_items():
    from huggingface_hub import hf_hub_download
    import pandas as pd
    d = pd.read_parquet(hf_hub_download("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet", repo_type="dataset"))
    items = []
    for cat in sorted(d.category.unique()):
        s = d[d.category == cat].sort_values("question_id")
        idx = list(range(len(s))); random.Random(1234).shuffle(idx)
        for i in idx[:N_PER]:
            r = s.iloc[i]; opts = list(r["options"])
            q = r["question"].strip() + "\n\nOptions:\n" + "\n".join(f"({L[k]}) {o}" for k, o in enumerate(opts))
            items.append(dict(uid=int(r["question_id"]), cat=cat, q=q, opts=opts, gold=f"({r['answer']})"))
    return items

def parse_cot(text):
    try:
        m = re.findall(r"answer is:?\s*\**\s*\(?([A-J])\)?(?![a-zA-Z])", text)
        if m: return f"({m[-1]})"
        m = re.findall(r"\(([A-J])\)", text)
        return f"({m[-1]})" if m else None
    except Exception:
        return None

NUMRE = r"(-?\d+(?:,\d{3})*(?:\.\d+)?)(?:\s*(?:[x×\*]|\\times)\s*10\s*\^\s*\{?\s*([-−]?\d+)\s*\}?|[eE]([-−]?\d+))?"
def first_num(s):
    m = re.search(NUMRE, s)
    if not m: return None
    try:
        v = float(m.group(1).replace(",", "")); e = m.group(2) or m.group(3)
        if e: v *= 10 ** int(e.replace("−", "-"))
        return v if math.isfinite(v) else None
    except Exception:
        return None

def parse_pal(out, opts):
    """total: option text / letter / unique contained text / nearest number within 2% (unique nearest)."""
    try:
        if not out: return None
        last = out.strip().splitlines()[-1].strip().strip(".'\"")
        lo = last.lower()
        if not lo: return None
        for k, t in enumerate(opts):
            if lo == t.lower().strip(". "): return f"({L[k]})"
        m = re.fullmatch(r"\(?([A-J])\)?", last)
        if m and L.index(m.group(1)) < len(opts): return f"({m.group(1)})"
        hit = [k for k, t in enumerate(opts) if len(t.strip()) >= 3 and t.lower().strip(". ") in lo]
        if len(hit) == 1: return f"({L[hit[0]]})"
        v = first_num(last)
        if v is not None:
            ds = []
            for k, t in enumerate(opts):
                w = first_num(t)
                if w is not None: ds.append((abs(v - w) / max(abs(w), 1e-12), k))
            ds.sort()
            if ds and ds[0][0] <= 0.02 and (len(ds) == 1 or ds[1][0] > ds[0][0]): return f"({L[ds[0][1]]})"
        hit = [k for k, t in enumerate(opts) if re.search(r"\b" + re.escape(lo) + r"\b", t.lower())]
        if len(hit) == 1: return f"({L[hit[0]]})"
        return None
    except Exception:
        return None

def run_code(text, timeout=10):
    m = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    code = m[0] if m else text
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code); path = f.name
    try: out = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception: out = ""
    try: os.unlink(path)
    except Exception: pass
    return out[-2000:]

FAKE_COT = "Step 1... So the answer is (B)."
FAKE_PAL = "```python\nprint(2.5)\n```"

def phase(model, tag, arms):
    items = load_items(); t0 = time.time()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    if not FAKE:
        from vllm import LLM, SamplingParams
        llm = LLM(model, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=4096, seed=SEED)
    chat = lambda c: tok.apply_chat_template([{"role": "user", "content": c}], tokenize=False, add_generation_prompt=True)
    for arm, n, temp in arms:   # arm in C/P; files {tag}{arm}{g|s}
        kind = "g" if temp == 0 else "s"
        fn = os.path.join(OUT, f"{tag}{arm}{kind}.jsonl.gz")
        if os.path.exists(fn): continue
        prompts = [chat(it["q"] + "\n\n" + (COT if arm == "C" else PAL)) for it in items]
        mx = 1024 if arm == "C" else 512
        if FAKE:
            texts = [[(FAKE_COT if arm == "C" else FAKE_PAL)] * n for _ in items]; ntok = [[10] * n for _ in items]
        else:
            outs = llm.generate(prompts, SamplingParams(n=n, temperature=temp, max_tokens=mx, seed=SEED))
            texts = [[c.text for c in o.outputs] for o in outs]; ntok = [[len(c.token_ids) for c in o.outputs] for o in outs]
        if arm == "P":
            flat = [x for o in texts for x in o]
            with ThreadPoolExecutor(16) as ex: runs = list(ex.map(lambda x: run_code(x, 10 if kind == "g" else 5), flat))
        with gzip.open(fn + ".tmp", "wt") as f:
            for k, it in enumerate(items):
                if arm == "C": ans = [parse_cot(x) for x in texts[k]]; outs_ = None
                else:
                    outs_ = runs[k * n:(k + 1) * n]; ans = [parse_pal(r, it["opts"]) for r in outs_]
                f.write(json.dumps(dict(uid=it["uid"], cat=it["cat"], gold=it["gold"], ans=ans, ntok=ntok[k],
                                        cap=[t >= mx for t in ntok[k]], out=[r[-150:] for r in outs_] if outs_ else None,
                                        text=texts[k][0][-1500:] if kind == "g" else None)) + "\n")
        os.replace(fn + ".tmp", fn)
        print(f"PHASE {tag}{arm}{kind} done {time.time()-t0:.0f}s", flush=True)

def vote(a):
    c = Counter(x for x in a if x)
    return c.most_common(1)[0][0] if c else None

def agree(a):   # pairwise agreement among samples, abstentions count as disagreement
    p = [(i, j) for i in range(len(a)) for j in range(i + 1, len(a))]
    return sum(a[i] is not None and a[i] == a[j] for i, j in p) / len(p) if p else 0

def analyze(out=OUT):
    R = {}
    for f in os.listdir(out):
        if f.endswith(".jsonl.gz"):
            R[f[:-9]] = {r["uid"]: r for r in map(json.loads, gzip.open(os.path.join(out, f), "rt"))}
    cats = sorted({r["cat"] for r in R["sCg"].values()})
    lines = ["cat           n | 1.5B: C   P  Punp  Cmaj4 Pmaj4 Ccap% | agrC agrP | Pvote prec cov | 3B: C   P   Punp"]
    tot = Counter()
    for cat in cats + ["MACRO"]:
        if cat == "MACRO":
            v = {k: tot[k] / len(cats) for k in tot}
        else:
            u = [k for k, r in R["sCg"].items() if r["cat"] == cat]; g = {k: R["sCg"][k]["gold"] for k in u}
            acc = lambda key, f=lambda r: r["ans"][0]: 100 * sum(f(R[key][k]) == g[k] for k in u) / len(u) if key in R else float("nan")
            unp = lambda key: 100 * sum(R[key][k]["ans"][0] is None for k in u) / len(u) if key in R else float("nan")
            pv = [(vote(R["sPs"][k]["ans"]), g[k]) for k in u] if "sPs" in R else []
            cov = [x for x in pv if x[0]]
            v = dict(n=len(u), C=acc("sCg"), P=acc("sPg"), Punp=unp("sPg"), Cm=acc("sCs", lambda r: vote(r["ans"])),
                     Pm=acc("sPs", lambda r: vote(r["ans"])), cap=100 * sum(R["sCg"][k]["cap"][0] for k in u) / len(u),
                     aC=sum(agree(R["sCs"][k]["ans"]) for k in u) / len(u) if "sCs" in R else float("nan"),
                     aP=sum(agree(R["sPs"][k]["ans"]) for k in u) / len(u) if "sPs" in R else float("nan"),
                     prec=100 * sum(a == b for a, b in cov) / max(len(cov), 1), cov=100 * len(cov) / len(u),
                     BC=acc("bCg"), BP=acc("bPg"), BPunp=unp("bPg"))
            for kk, x in v.items(): tot[kk] += x
        lines.append(f"{cat[:12]:12s} {v['n']:3.0f} | {v['C']:5.1f} {v['P']:5.1f} {v['Punp']:4.0f} {v['Cm']:5.1f} {v['Pm']:5.1f} {v['cap']:4.0f} |"
                     f" {v['aC']:.2f} {v['aP']:.2f} | {v['prec']:5.1f} {v['cov']:4.0f} | {v['BC']:5.1f} {v['BP']:5.1f} {v['BPunp']:4.0f}")
    txt = "\n".join(lines); print(txt)
    open(os.path.join(HERE if not FAKE else out, "results.txt"), "w").write(txt + "\n")
    return txt

def main():
    if len(sys.argv) > 1 and sys.argv[1] == "phase":
        rc = 0
        try:
            arms = [("C", 1, 0.0), ("P", 1, 0.0)] + ([("C", 4, 0.8), ("P", 4, 0.8)] if sys.argv[3] == "s" else [])
            phase(sys.argv[2], sys.argv[3], arms)
        except BaseException:
            import traceback; traceback.print_exc(); rc = 1
        sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)
    os.makedirs(OUT, exist_ok=True); rc = 0
    if not FAKE:
        try: import vllm
        except ImportError: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], timeout=1200)
    for model, tag, tmo in (("Qwen/Qwen2.5-1.5B-Instruct", "s", 1500), ("Qwen/Qwen2.5-3B-Instruct", "b", 900)):
        for attempt in range(2):
            try:
                r = subprocess.run([sys.executable, __file__, "phase", model, tag], timeout=tmo).returncode
            except subprocess.TimeoutExpired:
                r = -9
            print(f"MODEL {tag} attempt {attempt} rc {r}", flush=True)
            if r == 0: break
    try: analyze()
    except BaseException:
        import traceback; traceback.print_exc(); rc = 1
    print("DONE", rc); sys.stdout.flush(); os._exit(rc)

if __name__ == "__main__":
    main()
