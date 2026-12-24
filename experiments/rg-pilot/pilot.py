"""rg-pilot (#100, exploratory, Modal L4): does the BBH recipe's raw material (a PAL lever + precise own-vote labels) exist on
Reasoning Gym (open-thought, NeurIPS'25; pip reasoning-gym==0.1.19)? 24 tasks x 40 items (dataset seed 5001; later confirmatory
work uses other seeds = fresh items). Qwen2.5-1.5B CoT greedy + 4 samples, PAL greedy + 4 samples; Qwen2.5-3B CoT + PAL greedy.
Scoring: the task's own score_answer (correct = score >= 0.99). FAKE=1: CPU logic test with canned outputs."""
import gzip, json, math, os, random, re, subprocess, sys, tempfile, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
FAKE = bool(os.environ.get("FAKE"))
OUT = os.path.join(HERE, "out") if not FAKE else "/tmp/rg_fake"
N_PER = int(os.environ.get("N_PER", "40"))
DSEED = int(os.environ.get("DSEED", "5001"))
SEED = 9921
TASKS = ["basic_arithmetic", "gcd", "prime_factorization", "count_bits", "base_conversion", "calendar_arithmetic",
         "time_intervals", "letter_counting", "spell_backward", "word_sorting", "family_relationships", "knights_knaves",
         "syllogism", "zebra_puzzles", "shortest_path", "maze", "count_primes", "dice", "rotate_matrix", "leg_counting",
         "simple_equations", "polynomial_multiplication", "tower_of_hanoi", "game_of_life"]
COT = ("Think step by step. Then give your final answer inside <answer></answer> tags, exactly in the format the question asks for.")
PAL = ("Write a Python program that computes the answer to the question, then prints only the final answer, exactly in the "
       "format the question asks for. Output only the code in one ```python block.")

def datasets():
    import reasoning_gym as rg
    return {t: rg.create_dataset(t, seed=DSEED, size=N_PER) for t in TASKS}

def load_items():
    items = []
    for t, d in datasets().items():
        for i in range(N_PER):
            e = d[i]; items.append(dict(uid=f"{t}/{i}", cat=t, i=i, q=e["question"], gold=str(e["answer"])))
    return items

def parse_cot(text):
    try:
        m = re.findall(r"<answer>(.*?)</answer>", text, re.S)
        if m and m[-1].strip(): return m[-1].strip()
        return None
    except Exception:
        return None

def parse_pal(out, opts=None):
    try:
        o = (out or "").strip()
        return o if o else None
    except Exception:
        return None

def norm(a):
    return None if a is None else re.sub(r"\s+", " ", a.strip().lower().strip("."))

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

FAKE_COT = "Step 1... <answer>4</answer>"
FAKE_PAL = "```python\nprint(4)\n```"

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
        mx = 1024 if arm == "C" else 768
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
                    outs_ = runs[k * n:(k + 1) * n]; ans = [parse_pal(r) for r in outs_]
                f.write(json.dumps(dict(uid=it["uid"], cat=it["cat"], i=it["i"], gold=it["gold"], ans=ans, ntok=ntok[k],
                                        cap=[t >= mx for t in ntok[k]], out=[r[-300:] for r in outs_] if outs_ else None,
                                        text=texts[k][0][-1500:] if kind == "g" else None)) + "\n")
        os.replace(fn + ".tmp", fn)
        print(f"PHASE {tag}{arm}{kind} done {time.time()-t0:.0f}s", flush=True)

def vote(a):
    c = Counter(norm(x) for x in a if x)
    if not c: return None
    k = c.most_common(1)[0][0]
    return next(x for x in a if x and norm(x) == k)

def agree(a):   # pairwise agreement among samples, abstentions count as disagreement
    p = [(i, j) for i in range(len(a)) for j in range(i + 1, len(a))]
    return sum(a[i] is not None and norm(a[i]) == norm(a[j]) for i, j in p) / len(p) if p else 0

_DS = {}
def correct(uid, ans):
    """total: True iff the task's own verifier gives >= 0.99."""
    if ans is None: return False
    try:
        if not _DS: _DS.update(datasets())
        t, i = uid.split("/"); d = _DS[t]; sc = d.score_answer(answer=ans, entry=d[int(i)])
        return sc is not None and math.isfinite(float(sc)) and float(sc) >= 0.99
    except Exception:
        return False

def analyze(out=OUT):
    R = {}
    for f in os.listdir(out):
        if f.endswith(".jsonl.gz"):
            R[f[:-9]] = {r["uid"]: r for r in map(json.loads, gzip.open(os.path.join(out, f), "rt"))}
    cats = [t for t in TASKS if any(r["cat"] == t for r in R["sCg"].values())]
    lines = ["task          n | 1.5B: C   P  Punp  Cmaj4 Pmaj4 Ccap% | agrC agrP | Pvote prec cov | 3B: C   P   Punp"]
    tot = Counter(); nan = float("nan")
    for cat in cats + ["MACRO"]:
        if cat == "MACRO":
            v = {k: tot[k] / len(cats) for k in tot}
        else:
            u = [k for k, r in R["sCg"].items() if r["cat"] == cat]
            acc = lambda key, f=lambda r: r["ans"][0]: 100 * sum(correct(k, f(R[key][k])) for k in u) / len(u) if key in R else nan
            unp = lambda key: 100 * sum(R[key][k]["ans"][0] is None for k in u) / len(u) if key in R else nan
            pv = [(k, vote(R["sPs"][k]["ans"])) for k in u] if "sPs" in R else []
            cov = [x for x in pv if x[1]]
            v = dict(n=len(u), C=acc("sCg"), P=acc("sPg"), Punp=unp("sPg"), Cm=acc("sCs", lambda r: vote(r["ans"])),
                     Pm=acc("sPs", lambda r: vote(r["ans"])), cap=100 * sum(R["sCg"][k]["cap"][0] for k in u) / len(u),
                     aC=sum(agree(R["sCs"][k]["ans"]) for k in u) / len(u) if "sCs" in R else nan,
                     aP=sum(agree(R["sPs"][k]["ans"]) for k in u) / len(u) if "sPs" in R else nan,
                     prec=100 * sum(correct(k, a) for k, a in cov) / max(len(cov), 1), cov=100 * len(cov) / len(u),
                     BC=acc("bCg"), BP=acc("bPg"), BPunp=unp("bPg"))
            for kk, x in v.items(): tot[kk] += x
        lines.append(f"{cat[:13]:13s} {v['n']:3.0f} | {v['C']:5.1f} {v['P']:5.1f} {v['Punp']:4.0f} {v['Cm']:5.1f} {v['Pm']:5.1f} {v['cap']:4.0f} |"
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
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "reasoning-gym==0.1.19"], timeout=600)
    for model, tag, tmo in (("Qwen/Qwen2.5-1.5B-Instruct", "s", 1700), ("Qwen/Qwen2.5-3B-Instruct", "b", 800)):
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
