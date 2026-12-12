"""bbh-bimodal (#75, exploratory data run): BASE Qwen2.5-1.5B-Instruct PAL samples (greedy + 8 at T=0.8) on all items of 12 BBH
tasks, saving full program TEXTS (earlier gen files kept answers only), for (1) reading unmatched outputs / fixing parsers and
(2) a label-free strategy-bimodality detector. Gen code derived from bbh-diverse/run.py."""
from concurrent.futures import ThreadPoolExecutor

import argparse, gzip, json, math, os, random, re, subprocess, sys, tempfile, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = ["tracking_shuffled_objects_five_objects", "object_counting", "reasoning_about_colored_objects", "logical_deduction_three_objects",
         "logical_deduction_five_objects", "date_understanding", "temporal_sequences", "penguins_in_a_table", "navigate", "web_of_lies",
         "boolean_expressions", "multistep_arithmetic_two"]
ABBR = {"N": "object_counting", "F": "reasoning_about_colored_objects"}
TP = {"object_counting": "N", "reasoning_about_colored_objects": "P0"}   # training/eval prompt per task
TRACK, OTHER = [], TASKS
if os.environ.get("TASKS_OVERRIDE"): TASKS = os.environ["TASKS_OVERRIDE"].split(",")   # CPU smoke tests only
COT = ("Think step by step, keeping track of the full state after every step. "
       "End with a line of the form 'So the answer is X.' where X is the option letter in parentheses, e.g. (A).")
PAL = ("Write a short Python program that simulates the situation step by step with explicit variables "
       "for the state, then prints only the final answer: print the text of the correct option (not the letter). "
       "Output only the code in one ```python block.")
PAL_NAV = PAL.replace("print the text of the correct option (not the letter)", "print exactly Yes or No")
PAL_DYCK = PAL.replace("print the text of the correct option (not the letter)", "print only the closing brackets needed to complete the sequence, separated by spaces")
PAL_NUM = PAL.replace("print the text of the correct option (not the letter)", "print only the final number")
OPT = "print the text of the correct option (not the letter)"
PAL_NEUT = ("Write a short Python program that computes the answer to the question, then prints only the final answer: "
            + OPT + ". Output only the code in one ```python block.")
def pal_instr(t, p=None):
    p = p or TP.get(t, "P0"); base = PAL if p == "P0" else PAL_NEUT
    r = {"web_of_lies": "print exactly Yes or No", "navigate": "print exactly Yes or No",
         "dyck_languages": "print only the closing brackets needed to complete the sequence, separated by spaces",
         "object_counting": "print only the final number", "multistep_arithmetic_two": "print only the final number",
         "boolean_expressions": "print exactly True or False"}.get(t)
    return base.replace(OPT, r) if r else base
def canon_gold(t, g): return g.replace(" ", "") if t == "dyck_languages" else g.strip()
MINV = int(os.environ.get("MINV", "6"))
TRUNC = 510
NUMW = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen".split()

def options(q): return re.findall(r"^\(([A-R])\)\s*(.+?)\s*$", q, re.M)

def parse_cot(text):  # identical to bbh-mixvote2 parse_cot (mc branch) = strict scorer
    m = re.findall(r"answer is:?\s*\**\s*\(?([A-R])\)?(?![a-zA-Z])", text)
    if m: return f"({m[-1]})"
    m = re.findall(r"\(([A-R])\)", text)
    return f"({m[-1]})" if m else None

def parse_len(text, q):  # format-robust (pre-registered): answer stated in the final non-empty line, else strict
    try:
        lines = [l for l in text.strip().splitlines() if l.strip()]
        last = lines[-1] if lines else ""
        L = sorted(set(re.findall(r"\(([A-R])\)", last)))
        if len(L) == 1: return f"({L[0]})"
        m = re.findall(r"answer is:?\s*\**\s*\(?([A-R])\)?(?![a-zA-Z])", last)
        if m: return f"({m[-1]})"
        hit = [k for k, t in options(q) if t.lower().strip(".") in last.lower()]
        if len(hit) == 1 and "answer" in last.lower(): return f"({hit[0]})"   # option text only on an answer line (not mid-reasoning)
        return parse_cot(text)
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
    return out

def parse_pal(q, out, task=""):  # identical logic to bbh-mixvote2 parse_pal (mc + navigate)
    try:
        if not out: return None
        last = out.strip().splitlines()[-1].strip().strip(".'\"")
        if task == "dyck_languages":
            try:
                import ast; v = ast.literal_eval(last)
                if isinstance(v, (list, tuple)) and all(isinstance(e, str) for e in v): last = "".join(v)
            except Exception: pass
            x = re.sub(r"[^()\[\]{}<>]", "", last)
            return x or None
        if task == "boolean_expressions":
            l = last.lower(); return "True" if l == "true" else "False" if l == "false" else None
        if task in ("object_counting", "multistep_arithmetic_two"):
            n = re.findall(r"-?\d+(?:\.\d+)?", last)
            if len(n) != 1: return None
            v = float(n[0])
            return str(int(v)) if math.isfinite(v) and v == int(v) and abs(v) < 1e12 else None
        if task in ("navigate", "web_of_lies"):
            l = last.lower()
            return "Yes" if l in ("yes", "true") else "No" if l in ("no", "false") else None
        opts = options(q)
        if last.lower() in ("true", "false"):   # bbh-iter #73: Python booleans vs yes/no options
            w = "yes" if last.lower() == "true" else "no"
            hit = [L for L, t in opts if t.lower().strip(".") == w]
            if len(hit) == 1: return f"({hit[0]})"
        for L, t in opts:
            if last.lower() == t.lower().strip("."): return f"({L})"
        hit = [L for L, t in opts if t.lower().strip(".") in last.lower()]
        if len(hit) == 1: return f"({hit[0]})"
        m = re.fullmatch(r"\(?([A-R])\)?", last)
        if m: return f"({m.group(1)})"
        w = last.lower().strip(".")
        hit = [L for L, t in opts if w and re.search(r"\b" + re.escape(w) + r"\b", t.lower())]
        if len(hit) == 1: return f"({hit[0]})"
        if re.fullmatch(r"-?\d+(\.0+)?", last):   # bbh-colorfix: integer output vs number-word options
            v = int(float(last))
            if 0 <= v < len(NUMW):
                hit = [L for L, t in opts if t.lower().strip(".") == NUMW[v]]
                if len(hit) == 1: return f"({hit[0]})"
        return None
    except Exception:
        return None

def sign_p(f, b):
    n = f + b
    if n == 0: return 1.0
    k = min(f, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)

def load_items(n_per):
    """[(uid, task, split, question, gold)]; split by Random(1234) shuffle of each task's 250 items."""
    from huggingface_hub import hf_hub_download
    import pandas as pd
    items = []
    for t in TASKS:
        d = pd.read_parquet(hf_hub_download("lukaemon/bbh", f"{t}/test-00000-of-00001.parquet", repo_type="dataset"))
        idx = list(range(len(d))); random.Random(1234).shuffle(idx); h = len(idx) // 2
        for s, part in (("held", idx[:h]), ("train", idx[h:])):   # bbh-iter3 convention
            for i in part[:n_per]: items.append((f"{t}:{i}", t, s, d.iloc[i]["input"], canon_gold(t, d.iloc[i]["target"])))
    return items

class Gen:
    def __init__(self, a, lora=False):
        self.a = a
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
        if a.backend == "vllm":
            from vllm import LLM
            kw = dict(enable_lora=True, max_lora_rank=16, max_loras=1) if lora else {}
            self.llm = LLM(a.model, dtype="half", gpu_memory_utilization=0.85, max_model_len=2048, seed=a.seed, **kw)
        else:
            import torch
            from transformers import AutoModelForCausalLM
            self.dev = "cuda" if torch.cuda.is_available() else "cpu"
            self.base = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16 if self.dev == "cuda" else torch.float32).to(self.dev)
            self.model = self.base; self.lora = None
    def set_lora(self, path):
        if self.a.backend == "vllm": self.lora = path; return
        from peft import PeftModel
        self.model = PeftModel.from_pretrained(self.base, path).merge_and_unload() if path else self.base
    def chat(self, q, instr):
        return self.tok.apply_chat_template([{"role": "user", "content": q + "\n\n" + instr}], tokenize=False, add_generation_prompt=True)
    def __call__(self, prompts, n, temp, lora_id=0):
        a = self.a
        if a.backend == "vllm":
            from vllm import SamplingParams
            kw = {}
            if getattr(self, "lora", None):
                from vllm.lora.request import LoRARequest
                kw["lora_request"] = LoRARequest(f"a{lora_id}", lora_id, self.lora)
            outs = self.llm.generate(prompts, SamplingParams(n=n, temperature=temp, max_tokens=a.max_new), **kw)
            return [[c.text for c in o.outputs] for o in outs], [[len(c.token_ids) for c in o.outputs] for o in outs]
        import torch
        res, nt = [None] * len(prompts), [None] * len(prompts)
        bs = max(1, a.bs // n)
        for s in range(0, len(prompts), bs):
            ids = list(range(s, min(len(prompts), s + bs)))
            enc = self.tok([prompts[i] for i in ids], return_tensors="pt", padding=True).to(self.dev)
            kw = dict(do_sample=True, temperature=temp, top_p=1.0) if temp > 0 else dict(do_sample=False)
            with torch.no_grad():
                o = self.model.generate(**enc, max_new_tokens=a.max_new, num_return_sequences=n, pad_token_id=self.tok.eos_token_id, **kw)
            o = o[:, enc["input_ids"].shape[1]:]
            texts = self.tok.batch_decode(o, skip_special_tokens=True)
            lens = [int((r != self.tok.eos_token_id).sum()) for r in o]
            for j, i in enumerate(ids): res[i] = texts[j * n:(j + 1) * n]; nt[i] = lens[j * n:(j + 1) * n]
        return res, nt

def label_of(r):
    c = Counter(x for x in r["pal"] if x)
    if not c: return None
    lab, v = c.most_common(1)[0]
    return lab if v >= MINV else None

def plur(xs):
    c = Counter(x for x in xs if x)
    return c.most_common(1)[0][0] if c else None


def phase_gen(a):
    tasks = TASKS if a.gen_tasks == "all" else a.gen_tasks.split("+")
    items = [x for x in load_items(a.n_per) if x[1] in tasks]
    g = Gen(a); t0 = time.time()
    pp = [g.chat(q, pal_instr(t)) for _, t, _, q, _ in items]
    pg, pgn = g(pp, 1, 0.0); ps, psn = g(pp, a.k_pal, a.gen_temp)
    print(f"gen done {len(items)} items {time.time()-t0:.0f}s", flush=True)
    m = 1 + a.k_pal
    texts = [t for i in range(len(items)) for t in pg[i] + ps[i]]
    with ThreadPoolExecutor(8) as ex: outs = list(ex.map(run_code, texts))
    by = {}
    for j, (uid, t, s, q, gold) in enumerate(items):
        po = outs[j * m:(j + 1) * m]
        by.setdefault(t, []).append(dict(uid=uid, split=s, q=q, gold=gold, texts=pg[j] + ps[j], ntok=pgn[j] + psn[j],
                                         pal=[parse_pal(q, o, t) for o in po], outs=[o[-120:] for o in po]))
    st = {}
    for t, R in by.items():
        with gzip.open(os.path.join(a.out, f"gen_{t}.jsonl.gz"), "wt") as f:
            for r in R: f.write(json.dumps(r) + "\n")
        n = len(R); ns = sum(len(r["pal"]) - 1 for r in R)
        st[t] = dict(n=n, greedy=sum(r["pal"][0] == r["gold"] for r in R) / n,
                     vote=sum(plur(r["pal"][1:]) == r["gold"] for r in R) / n,
                     sample=sum(x == r["gold"] for r in R for x in r["pal"][1:]) / max(1, ns),
                     unmatched=sum(x is None for r in R for x in r["pal"]) / max(1, n * m),
                     noexec=sum(o == "" for r in R for o in r["outs"]) / max(1, n * m),
                     cap=sum(x >= TRUNC for r in R for x in r["ntok"]) / max(1, n * m))
    json.dump(st, open(os.path.join(a.out, f"stats_{a.gen_file}.json"), "w"), indent=1); print("gen stats", json.dumps(st), flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all"); ap.add_argument("--backend", default="auto")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct"); ap.add_argument("--n_per", type=int, default=125)
    ap.add_argument("--k_pal", type=int, default=8); ap.add_argument("--max_new", type=int, default=512)
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--seed", type=int, default=7501); ap.add_argument("--gen_temp", type=float, default=0.8)
    ap.add_argument("--gen_file", default="g0"); ap.add_argument("--gen_tasks", default="all"); ap.add_argument("--work", default="/tmp/bbhbimodal"); ap.add_argument("--out", default=HERE)
    a = ap.parse_args(); os.makedirs(a.work, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    if a.phase != "all":
        rc = 0
        try: phase_gen(a)
        except BaseException:
            import traceback; traceback.print_exc(); rc = 1
        sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)
    T0 = time.time()
    if a.backend == "auto":
        a.backend = "hf"
        try:
            try: import vllm
            except ImportError: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], timeout=1200, check=True)
            try: import cutlass
            except Exception: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nvidia-cutlass-dsl"], timeout=600, check=False)
            subprocess.run([sys.executable, "-c", "from vllm import LLM, SamplingParams; "
                            f"l=LLM('{a.model}', dtype='half', max_model_len=1024, gpu_memory_utilization=0.5); "
                            "print('VLLM_OK', l.generate(['2+2='], SamplingParams(max_tokens=8))[0].outputs[0].text)"], timeout=900, check=True)
            a.backend = "vllm"
        except Exception as e: print("vLLM unavailable, falling back to HF:", repr(e)[:300], flush=True)
    try:
        import torch; ngpu = torch.cuda.device_count()
    except Exception: ngpu = 0
    print(f"backend={a.backend} ngpu={ngpu}", flush=True)
    me = [sys.executable, os.path.abspath(__file__), "--phase", "gen", "--backend", a.backend, "--model", a.model]
    def run(ex, gpu):
        e = dict(os.environ)
        if ngpu: e["CUDA_VISIBLE_DEVICES"] = str(gpu)
        return subprocess.Popen(me + ex, env=e)
    def fin(p, tag):
        try: rc = p.wait(timeout=5400)
        except subprocess.TimeoutExpired: p.kill(); rc = -9
        print(f"PHASE {tag} rc={rc} ({(time.time()-T0)/60:.0f} min)", flush=True); return rc
    sm_out = a.work + "_smoke"
    p = run(["--n_per", "1", "--k_pal", "2", "--max_new", "256", "--out", sm_out, "--gen_file", "smoke"], 0)
    if fin(p, "smoke") != 0: print("smoke failed"); sys.stdout.flush(); os._exit(1)
    if os.environ.get("SMOKE_ONLY"): print(open(os.path.join(sm_out, "stats_smoke.json")).read()); sys.stdout.flush(); os._exit(0)
    lanes = [TASKS[0::2], TASKS[1::2]] if ngpu >= 2 else [TASKS]
    ps = [(run(["--gen_tasks", "+".join(ts), "--gen_file", f"g{i}", "--seed", str(a.seed + i)], i), ts) for i, ts in enumerate(lanes)]
    for i, (p, ts) in enumerate(ps):
        if fin(p, f"gen lane {i}") != 0:   # one retry (transient hub errors)
            fin(run(["--gen_tasks", "+".join(ts), "--gen_file", f"g{i}", "--seed", str(a.seed + i)], i), f"gen lane {i} retry")
    print("DONE"); sys.stdout.flush(); os._exit(0)

if __name__ == "__main__":
    main()
