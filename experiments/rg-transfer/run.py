"""rg-transfer (#105): do RG-trained PAL DPO adapters (verifier labels VERA/VERB, own-vote labels LFA/LFB; trained exactly as in
rg-recipe/rg-labelablate, same gen seed) change Qwen2.5-1.5B PAL greedy on BBH (22 tasks, all items, bbh-router PAL prompts/parser)
and GSM8K test (1319)? Phase evalx; programs run REPL-style (all blocks joined, trailing bare expression printed).
Previous doc: rg-labelablate (#104): rg-recipe run.py + kind LFC (own-vote pairs, gold-filtered) and a 2nd VER seed. Original doc:
rg-recipe (#101): the BBH label-free recipe on Reasoning Gym (24 tasks, fresh dataset seeds), Kaggle 2xT4.
Qwen2.5-1.5B-Instruct: label-free PAL DPO (own-vote labels, 2 seeds: LF1, LF2) + verifier-labelled PAL DPO upper bound (VER),
PAL greedy eval; BASE CoT greedy / CoT 5 samples / PAL greedy; Qwen2.5-3B-Instruct CoT greedy + PAL greedy.
Items: RG seeds train 6101 (60/task), probe 6201 (20/task, router only), eval 6301 (50/task). Scored in-job by each task's
score_answer (>= 0.99). PYTHONHASHSEED=0 everywhere (polynomial_multiplication items depend on it, #101).
Training code copied from bbh-router/run.py (pairs: per-task cap 40, total cap 960). FAKE=1: CPU logic test, canned outputs."""
import argparse, gzip, json, math, os, random, re, subprocess, sys, tempfile, time, hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
FAKE = os.environ.get("FAKE") == "1"
TASKS = ["basic_arithmetic", "gcd", "prime_factorization", "count_bits", "base_conversion", "calendar_arithmetic",
         "time_intervals", "letter_counting", "spell_backward", "word_sorting", "family_relationships", "knights_knaves",
         "syllogism", "zebra_puzzles", "shortest_path", "maze", "count_primes", "dice", "rotate_matrix", "leg_counting",
         "simple_equations", "polynomial_multiplication", "tower_of_hanoi", "game_of_life"]
SEEDS = dict(train=6101, probe=6201, eval=6301)
COT = "Think step by step. Then give your final answer inside <answer></answer> tags, exactly in the format the question asks for."
PAL = ("Write a Python program that computes the answer to the question, then prints only the final answer, exactly in the "
       "format the question asks for. Output only the code in one ```python block.")
MINV = int(os.environ.get("MINV", "5"))   # label = majority answer with >= 5 of 9 votes
PER_TASK = int(os.environ.get("PER_TASK", "40")); MAXP = 960

_DS = {}
def ds(split, n):
    key = (split, n)
    if key not in _DS:
        import reasoning_gym as rg
        _DS[key] = {t: rg.create_dataset(t, seed=SEEDS[split], size=n) for t in TASKS}
    return _DS[key]

def load_items(split, n):
    D = ds(split, n)
    return [dict(uid=f"{split}/{t}/{i}", task=t, split=split, i=i, q=D[t][i]["question"]) for t in TASKS for i in range(n)]

def qhash(items): return hashlib.md5("".join(it["q"] for it in items).encode()).hexdigest()[:10]

def score(split, n, it, ans):
    """total: True iff the task's own verifier gives >= 0.99."""
    if ans is None: return False
    try:
        d = ds(split, n)[it["task"]]; sc = d.score_answer(answer=ans, entry=d[it["i"]])
        return sc is not None and math.isfinite(float(sc)) and float(sc) >= 0.99
    except Exception:
        return False

def norm_num(a):
    if a is None: return None
    a = a.strip()
    if re.fullmatch(r"-?\d+\.0+", a): a = a.split(".")[0]
    return a or None

def _boxed(t):
    i = t.rfind("\\boxed{")
    if i < 0: return None
    j = i + 7; d = 1; s = j
    while j < len(t) and d:
        d += {"{": 1, "}": -1}.get(t[j], 0); j += 1
    return t[s:j - 1] if d == 0 else None

def _clean(a):
    if a is None: return None
    a = re.sub(r"\\text\{([^}]*)\}", r"\1", a)
    a = re.sub(r"\\d?frac\{([^}]*)\}\{([^}]*)\}", r"\1/\2", a)
    return a.replace("\\,", "").replace("$", "").strip().strip("*").strip() or None

def parse_cot(t):
    """lenient chain (rg-pilot/lenient.py, #101): <answer> tags -> last boxed -> short whole text -> last bold -> 'answer is'."""
    try:
        if not t: return None
        m = re.findall(r"<answer>(.*?)</answer>", t, re.S)
        if m and m[-1].strip(): return norm_num(m[-1].strip())
        b = _boxed(t)
        if b: return norm_num(_clean(b))
        s = t.strip()
        if len(s) <= 80 and s.count("\n") <= 1: return norm_num(_clean(s))
        m = re.findall(r"\*\*([^*\n]{1,120})\*\*", s[-400:])
        if m: return norm_num(_clean(m[-1]))
        m = re.findall(r"answer is[:\s]+([^\n]{1,120}?)\.?\s*$", s, re.I | re.M)
        if m: return norm_num(_clean(m[-1]))
        return None
    except Exception:
        return None

def parse_pal(out):
    try: return norm_num((out or "").strip())
    except Exception: return None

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

def vote(a):
    c = Counter(x for x in a if x)
    return c.most_common(1)[0][0] if c else None

class Gen:
    def __init__(self, a, model, lora=False):
        self.a = a
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model)
        self.lora = None
        if not FAKE:
            from vllm import LLM
            kw = dict(enable_lora=True, max_lora_rank=16, max_loras=1) if lora else {}
            self.llm = LLM(model, dtype="half", gpu_memory_utilization=0.85, max_model_len=4096, seed=a.seed, **kw)
    def chat(self, q, instr):
        return self.tok.apply_chat_template([{"role": "user", "content": q + "\n\n" + instr}], tokenize=False, add_generation_prompt=True)
    def __call__(self, prompts, n, temp, mx, lora_id=0):
        if FAKE:
            c = "```python\nprint(4)\n```" if mx == 768 else "So <answer>4</answer>"
            return [[c if k % 2 == 0 else "```python\nprint(5)\n```" if mx == 768 else "<answer>5</answer>" for k in range(n)] for _ in prompts], [[12] * n for _ in prompts]
        from vllm import SamplingParams
        kw = {}
        if self.lora:
            from vllm.lora.request import LoRARequest
            kw["lora_request"] = LoRARequest(f"a{lora_id}", lora_id, self.lora)
        outs = self.llm.generate(prompts, SamplingParams(n=n, temperature=temp, max_tokens=mx, seed=self.a.seed), **kw)
        return [[c.text for c in o.outputs] for o in outs], [[len(c.token_ids) for c in o.outputs] for o in outs]

def gen_pal(g, items, n, temp, lora_id=0):
    texts, nt = g([g.chat(it["q"], PAL) for it in items], n, temp, 768, lora_id)
    flat = [x for o in texts for x in o]
    with ThreadPoolExecutor(16) as ex: runs = list(ex.map(lambda x: run_code(x, 10 if temp == 0 else 5), flat))
    return texts, nt, [runs[k * n:(k + 1) * n] for k in range(len(items))]

RUN2 = os.environ.get("RUN2", "1") == "1"   # #102 rerun of the phases that OOMed in run 1

def killgroup(p):
    import signal
    try: os.killpg(p.pid, signal.SIGKILL)
    except Exception: pass

def gpumem(gpu):
    try: print("GPUMEM", subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout.replace("\n", " | "), flush=True)
    except Exception: pass

def write(path, rows):
    with gzip.open(path + ".tmp", "wt") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    os.replace(path + ".tmp", path)

def phase_gen(a):
    items = load_items("train", a.n_train); t0 = time.time()
    print("QHASH train", qhash(items), flush=True)
    g = Gen(a, a.model)
    tg, ng, rg_ = gen_pal(g, items, 1, 0.0); ts, ns, rs = gen_pal(g, items, a.k_pal, 0.8)
    rows = []
    for k, it in enumerate(items):
        texts = tg[k] + ts[k]; outs = rg_[k] + rs[k]; ans = [parse_pal(o) for o in outs]
        ok = [score("train", a.n_train, it, x) for x in ans]
        rows.append(dict(it, texts=texts, ans=ans, ok=ok, ntok=ng[k] + ns[k], outs=[o[-200:] for o in outs]))
    json.dump(rows, open(os.path.join(a.work, "gen.json"), "w"))
    write(os.path.join(a.out, "gen_answers.jsonl.gz"), [{k: r[k] for k in ("uid", "task", "ans", "ok", "ntok", "outs")} for r in rows])
    st = {}
    for t in TASKS:
        R = [r for r in rows if r["task"] == t]; L = [(r, label_of(r)) for r in R]; Lc = [(r, l) for r, l in L if l]
        st[t] = dict(n=len(R), greedy=sum(r["ok"][0] for r in R) / max(1, len(R)), cov=len(Lc) / max(1, len(R)),
                     prec=sum(r["ok"][r["ans"].index(l)] for r, l in Lc) / max(1, len(Lc)),
                     unparsed=sum(x is None for r in R for x in r["ans"]) / max(1, sum(len(r["ans"]) for r in R)))
    json.dump(st, open(os.path.join(a.out, "gen_stats.json"), "w"), indent=1)
    print(f"gen done {time.time()-t0:.0f}s", json.dumps(st)[:1500], flush=True)

def label_of(r):
    c = Counter(x for x in r["ans"] if x)
    if not c: return None
    lab, v = c.most_common(1)[0]
    return lab if v >= MINV else None

def build_pairs(rows, seed, kind):
    """kind LF: chosen = samples giving the own-vote label, rejected = parsed samples giving another answer.
    kind VER: chosen = verifier-correct samples, rejected = parsed verifier-wrong samples. Per-task cap PER_TASK, total MAXP."""
    rng = random.Random(seed); byt = {t: [] for t in TASKS}; st = Counter()
    for r in rows:
        if kind in ("LF", "LFC"):
            lab = label_of(r)
            if lab is None: continue
            if kind == "LFC" and not r["ok"][r["ans"].index(lab)]: continue   # oracle filter: drop wrong own-vote labels
            ch = [t for t, x in zip(r["texts"], r["ans"]) if x == lab]
            rj = [t for t, x in zip(r["texts"], r["ans"]) if (x is not None or MINV == 1) and x != lab]
            right = r["ok"][r["ans"].index(lab)]
        else:
            ch = [t for t, o in zip(r["texts"], r["ok"]) if o]
            rj = [t for t, x, o in zip(r["texts"], r["ans"], r["ok"]) if (x is not None or MINV == 1) and not o]
            right = True
        ch, rj = list(dict.fromkeys(ch)), list(dict.fromkeys(rj))
        if not ch or not rj: continue
        rng.shuffle(ch); rng.shuffle(rj)
        for c, j in list(zip(ch, rj))[:4]:
            byt[r["task"]].append((r["q"], c, j, r["task"])); st[f"{r['task']}_chosen_correct"] += right
    P = []
    for t in TASKS:
        rng.shuffle(byt[t]); P += byt[t][:PER_TASK]; st[f"{t}_pairs"] = min(PER_TASK, len(byt[t]))
    rng.shuffle(P); P = P[:MAXP]
    st["chosen_correct_frac"] = round(sum(st[f"{t}_chosen_correct"] for t in TASKS) / max(1, sum(len(byt[t]) for t in TASKS)), 3)
    return P, dict(st)

def seq_logp(model, ids, att, lab):
    import torch
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
    tgt = lab[:, 1:]; mask = tgt != -100
    lp = torch.gather(logits.log_softmax(-1), 2, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (lp * mask).sum(-1), mask.sum(-1)

def phase_train(a):
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    try:
        import peft.import_utils as _iu, peft.tuners.lora.torchao as _lt
        _iu.is_torchao_available = lambda: False; _lt.is_torchao_available = lambda: False
    except Exception as e: print("torchao patch skipped:", e, flush=True)
    rows = json.load(open(os.path.join(a.work, "gen.json")))
    data_, stats = build_pairs(rows, a.train_seed, a.kind)
    print("PAIRS", a.name, a.kind, len(data_), "chosen_correct", stats.get("chosen_correct_frac"), flush=True)
    if not data_ and os.environ.get("PER_TASK") == "2": print("smoke: no pairs for", a.name, "- skipping train"); return
    cuda = torch.cuda.is_available(); dev = "cuda" if cuda else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    def enc(q, t):
        msgs = [{"role": "user", "content": q + "\n\n" + PAL}]
        pr = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": t}], tokenize=False)
        pi, fi = tok(pr)["input_ids"], tok(full)["input_ids"][:a.max_len]
        return fi, [-100] * len(pi) + fi[len(pi):]
    data = [(enc(q, c), enc(q, j)) for q, c, j, tk in data_]
    stats["pairs"] = len(data); print("train stats", json.dumps(stats), flush=True)
    torch.manual_seed(a.train_seed); t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16 if cuda else torch.float32).to(dev)
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for p in model.parameters():
        if p.requires_grad: p.data = p.data.float()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    mb, acc = a.mb, max(1, 16 // a.mb)
    total = math.ceil(len(data) * a.epochs / (mb * acc)); warm = max(1, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=cuda); step = 0; rng = random.Random(a.train_seed); hist = []
    model.train()
    for ep in range(a.epochs):
        order = list(range(len(data))); rng.shuffle(order)
        for s in range(0, len(order), mb):
            seqs = [data[j][0] for j in order[s:s + mb]] + [data[j][1] for j in order[s:s + mb]]
            n = len(seqs) // 2; L = max(len(x[0]) for x in seqs)
            ids = torch.tensor([x[0] + [tok.pad_token_id] * (L - len(x[0])) for x in seqs], device=dev)
            lab = torch.tensor([x[1] + [-100] * (L - len(x[1])) for x in seqs], device=dev)
            att = torch.tensor([[1] * len(x[0]) + [0] * (L - len(x[0])) for x in seqs], device=dev)
            with torch.no_grad(), model.disable_adapter(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                ref, _ = seq_logp(model, ids, att, lab)
            with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                pol, ntok = seq_logp(model, ids, att, lab)
            margin = a.beta * ((pol[:n] - ref[:n]) - (pol[n:] - ref[n:]))
            dpo = -torch.nn.functional.logsigmoid(margin).mean()
            nll = -(pol[:n] / ntok[:n].clamp(min=1)).mean()
            scaler.scale((dpo + a.alpha * nll) / acc).backward()
            hist.append((dpo.item(), nll.item(), (margin > 0).float().mean().item(), margin.mean().item() / a.beta))
            if (s // mb + 1) % acc == 0 or s + mb >= len(order):
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(); sched.step(); step += 1
                if step % 10 == 0:
                    h = hist[-10 * acc:]; m4 = [sum(x[k] for x in h) / len(h) for k in range(4)]
                    print(f"{a.name} step {step}/{total} dpo {m4[0]:.4f} nll {m4[1]:.4f} acc {m4[2]:.3f} margin {m4[3]:.3f}", flush=True)
    model.save_pretrained(os.path.join(a.work, f"lora_{a.name}"))
    h0, h1 = hist[:40] or [(0, 0, 0, 0)], hist[-40:] or [(0, 0, 0, 0)]
    log = dict(stats=stats, kind=a.kind, train_seed=a.train_seed, steps=step, total=total, secs=round(time.time() - t0),
               first=[round(sum(x[k] for x in h0) / len(h0), 4) for k in range(4)], last=[round(sum(x[k] for x in h1) / len(h1), 4) for k in range(4)])
    json.dump(log, open(os.path.join(a.out, f"train_log_{a.name}.json"), "w"), indent=1)
    print(f"trained {a.name}: {json.dumps(log)[:600]} (dpo, nll, pair-acc, logratio margin)", flush=True)

def eval_items(a, splits):
    return [it for sp in splits for it in load_items(sp, a.n_probe if sp == "probe" else a.n_eval)]

def nn(a, sp): return a.n_probe if sp == "probe" else a.n_eval

def save_eval(a, name, items, texts, nt, ans, keep_text=True):
    rows = []
    for k, it in enumerate(items):
        rows.append(dict(uid=it["uid"], task=it["task"], split=it["split"], ans=ans[k], ntok=nt[k],
                         ok=[score(it["split"], nn(a, it["split"]), it, x) for x in ans[k]],
                         text=texts[k][0][-800:] if keep_text else None))
    write(os.path.join(a.out, f"eval_{name}.jsonl.gz"), rows)
    accs = {sp: round(100 * sum(r["ok"][0] for r in rows if r["split"] == sp) / max(1, sum(r["split"] == sp for r in rows)), 1) for sp in ("probe", "eval")}
    print(f"eval {name}: first-answer acc {accs}", flush=True)

def phase_evalbase(a):
    """BASE arms of one model. 1.5B (tag s): CoT greedy, CoT 5 samples, PAL greedy on probe+eval. 3B (tag b): CoT/PAL greedy on eval."""
    t0 = time.time(); g = Gen(a, a.model)
    items = eval_items(a, ["probe", "eval"] if a.tag == "s" else ["eval"])
    print("QHASH", a.tag, qhash([it for it in items if it["split"] == "eval"]), flush=True)
    for arm, n, temp in ([("Cg", 1, 0.0), ("Pg", 1, 0.0), ("Cs", 5, 0.8)] if a.tag == "s" else [("Cg", 1, 0.0), ("Pg", 1, 0.0)]):
        if os.path.exists(os.path.join(a.out, f"eval_{a.tag}{arm}.jsonl.gz")): continue
        if arm[0] == "C":
            texts, nt = g([g.chat(it["q"], COT) for it in items], n, temp, 1024)
            ans = [[parse_cot(x) for x in o] for o in texts]
        else:
            texts, nt, runs = gen_pal(g, items, n, temp)
            ans = [[parse_pal(x) for x in r] for r in runs]
        save_eval(a, a.tag + arm, items, texts, nt, ans, keep_text=(n == 1))
        print(f"evalbase {a.tag}{arm} {time.time()-t0:.0f}s", flush=True)

def phase_evallora(a):
    items = eval_items(a, ["probe", "eval"]); g = Gen(a, a.model, lora=True)
    print("QHASH lora", qhash([it for it in items if it["split"] == "eval"]), flush=True)
    for j, arm in enumerate(a.arms.split(",")):
        p = os.path.join(a.work, f"lora_{arm}")
        if not os.path.exists(p) and not FAKE: print(f"skip {arm}: no adapter", flush=True); continue
        g.lora = p; t0 = time.time()
        texts, nt, runs = gen_pal(g, items, 1, 0.0, lora_id=j + 1)
        save_eval(a, arm, items, texts, nt, [[parse_pal(x) for x in r] for r in runs])
        print(f"evallora {arm} {time.time()-t0:.0f}s", flush=True)

import ast
sys.path.insert(0, HERE)
GSM_PAL = "Write a Python program that computes the answer to the question, then prints only the final number. Output only the code in one ```python block."

def repl_code(text):
    m = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    code = "\n".join(m) if m else text
    try:
        tree = ast.parse(code)
        if tree.body and isinstance(tree.body[-1], ast.Expr) and not (isinstance(tree.body[-1].value, ast.Call)
                and getattr(tree.body[-1].value.func, "id", "") == "print"):
            tree.body[-1] = ast.Expr(ast.Call(ast.Name("print", ast.Load()), [tree.body[-1].value], []))
            code = ast.unparse(ast.fix_missing_locations(tree))
    except Exception:
        pass
    return code

def run_repl(text, timeout=10):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(repl_code(text)); p = f.name
    try: out = subprocess.run([sys.executable, p], capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception: out = ""
    try: os.unlink(p)
    except Exception: pass
    return out[-2000:]

def gsm_num(s):
    try:
        n = re.findall(r"-?\d+(?:\.\d+)?", (s or "").replace(",", "").replace("$", ""))
        if not n: return None
        v = float(n[-1])
        if not math.isfinite(v): return None
        return str(int(round(v))) if abs(v - round(v)) < 1e-6 else str(round(v, 4))
    except Exception: return None

def x_items(a):
    """[(uid, bench, task, q, gold, instr)] : BBH 22 tasks all items (split tag kept in uid), GSM8K test."""
    import bbhlib as B
    from huggingface_hub import hf_hub_download
    import pandas as pd
    n = int(os.environ.get("XN", "1000"))
    its = [(f"bbh:{u}:{sp}", "bbh", t, q, g, B.pal_instr(t)) for u, t, sp, q, g in B.load_items(n)]
    d = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset"))
    for i in range(min(len(d), 2 * n)):
        its.append((f"gsm:{i}", "gsm", "gsm8k", d.iloc[i]["question"], gsm_num(d.iloc[i]["answer"].split("####")[-1]), GSM_PAL))
    return its

def x_parse(it, out):
    import bbhlib as B
    if it[1] == "gsm": return gsm_num(out.strip().splitlines()[-1]) if out.strip() else None
    return B.parse_pal(it[3], out, it[2])

def phase_evalx(a):
    items = x_items(a)
    print("QHASH x", hashlib.md5("".join(it[3] for it in items).encode()).hexdigest()[:10], len(items), flush=True)
    g = Gen(a, a.model, lora=True)
    for j, arm in enumerate(a.arms.split(",")):
        if arm == "BASE": g.lora = None
        else:
            p = os.path.join(a.work, f"lora_{arm}")
            if not os.path.exists(p) and not FAKE: print(f"skip {arm}: no adapter", flush=True); continue
            g.lora = p
        t0 = time.time()
        texts, nt = g([g.chat(it[3], it[5]) for it in items], 1, 0.0, 768, lora_id=j + 1)
        with ThreadPoolExecutor(16) as ex: outs = list(ex.map(lambda o: run_repl(o[0]), texts))
        rows = []
        for it, o, n_, out in zip(items, texts, nt, outs):
            x = x_parse(it, out)
            rows.append(dict(uid=it[0], bench=it[1], task=it[2], gold=it[4], ans=x, ok=(x is not None and x == it[4]),
                             ntok=n_[0], out=out[-150:], text=o[0][-1500:]))
        write(os.path.join(a.out, f"evalx_{arm}.jsonl.gz"), rows)
        acc = {b: round(100 * sum(r["ok"] for r in rows if r["bench"] == b) / max(1, sum(r["bench"] == b for r in rows)), 1) for b in ("bbh", "gsm")}
        print(f"evalx {arm}: micro acc {acc} {time.time()-t0:.0f}s", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all"); ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--big", default="Qwen/Qwen2.5-3B-Instruct"); ap.add_argument("--tag", default="s")
    ap.add_argument("--n_train", type=int, default=60); ap.add_argument("--n_probe", type=int, default=20); ap.add_argument("--n_eval", type=int, default=50)
    ap.add_argument("--k_pal", type=int, default=8); ap.add_argument("--seed", type=int, default=10101)
    ap.add_argument("--beta", type=float, default=0.1); ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--mb", type=int, default=1)
    ap.add_argument("--max_len", type=int, default=1536); ap.add_argument("--train_seed", type=int, default=10111)
    ap.add_argument("--name", default="LF1"); ap.add_argument("--kind", default="LF"); ap.add_argument("--arms", default="LF1,LF2,VER")
    ap.add_argument("--work", default="/tmp/rgr"); ap.add_argument("--out", default=os.path.join(HERE, "out"))
    a = ap.parse_args(); os.makedirs(a.work, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    if a.phase != "all":   # hard-exit either way (vLLM shutdown hangs, m3-stack run 1)
        rc = 0
        try: {"gen": phase_gen, "train": phase_train, "evalbase": phase_evalbase, "evallora": phase_evallora, "evalx": phase_evalx}[a.phase](a)
        except BaseException:
            import traceback; traceback.print_exc(); rc = 1
        sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)
    T0 = time.time(); LIMIT = float(os.environ.get("JOB_MIN", "190")) * 60
    if not FAKE:
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "reasoning-gym==0.1.19"], timeout=900, check=True)
            try: import vllm, peft
            except ImportError: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "peft"], timeout=1200, check=True)
            try: import cutlass
            except Exception: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nvidia-cutlass-dsl"], timeout=600, check=False)
            _ck = subprocess.Popen([sys.executable, "-c", "from vllm import LLM, SamplingParams; "
                            f"l=LLM('{a.model}', dtype='half', max_model_len=4096, gpu_memory_utilization=0.85, enable_lora=True, max_lora_rank=16, max_loras=1); "
                            "print('VLLM_OK', l.generate(['2+2='], SamplingParams(max_tokens=8))[0].outputs[0].text)"], start_new_session=True)
            try: _rc = _ck.wait(timeout=900)
            finally: killgroup(_ck)
            if _rc != 0: raise RuntimeError(f"vLLM check rc={_rc}")
        except Exception as e:
            print("ABORT: setup / vLLM check failed:", repr(e)[:300], flush=True); sys.stdout.flush(); os._exit(1)
    try:
        import torch; ngpu = torch.cuda.device_count()
    except Exception: ngpu = 0
    print(f"ngpu={ngpu}", flush=True)
    me = [sys.executable, os.path.abspath(__file__)]

    def flow(sm):
        import threading
        w = a.work + ("_smoke" if sm else ""); out = (a.work + "_smoke_out") if sm else a.out; os.makedirs(out, exist_ok=True)
        C = ["--work", w, "--out", out] + (["--n_train", "2", "--n_probe", "1", "--n_eval", "1", "--k_pal", "3", "--max_len", "700"] if sm else [])
        env = dict(os.environ, PYTHONHASHSEED="0"); env.update(dict(MINV="1", PER_TASK="2", XN="2") if sm else {})
        def run(ph, ex, gpu):
            e = dict(env); e["MASTER_PORT"] = str(29500 + gpu)
            if ngpu: e["CUDA_VISIBLE_DEVICES"] = str(gpu if ngpu >= 2 else 0)
            p = subprocess.Popen(me + ["--phase", ph] + C + ex, env=e, start_new_session=True)
            try: rc = p.wait(timeout=1500 if sm else max(600, LIMIT - (time.time() - T0)))
            except subprocess.TimeoutExpired: rc = -9
            killgroup(p); gpumem(gpu)
            print(f"{'SMOKE ' if sm else ''}PHASE {ph} {' '.join(ex)[:60]} gpu{gpu} rc={rc} (total {(time.time()-T0)/60:.0f} min)", flush=True)
            if rc != 0 and not sm:   # one retry
                p = subprocess.Popen(me + ["--phase", ph] + C + ex, env=e, start_new_session=True)
                try: rc = p.wait(timeout=max(600, LIMIT - (time.time() - T0)))
                except subprocess.TimeoutExpired: rc = -9
                killgroup(p); gpumem(gpu)
                print(f"RETRY PHASE {ph} rc={rc}", flush=True)
            return rc
        gen_done = threading.Event(); res = {}
        RC = []
        def tail(g, ver, lf, seeds):   # deciding arm first: train+eval VER, then LF if time allows
            RC.append(run("train", ["--name", ver, "--kind", "VER", "--train_seed", seeds[0]], g))
            RC.append(run("evalx", ["--arms", ver, "--seed", str(a.seed + 3)], g))
            if sm or (time.time() - T0) < LIMIT - 45 * 60:
                RC.append(run("train", ["--name", lf, "--kind", "LF", "--train_seed", seeds[1]], g))
                RC.append(run("evalx", ["--arms", lf, "--seed", str(a.seed + 3)], g))
            else: print(f"time guard: skipping {lf}", flush=True)
        def lane0():
            res["gen"] = run("gen", ["--seed", str(a.seed)], 0); gen_done.set(); RC.append(res["gen"])
            if res["gen"] != 0: return
            tail(0, "VERA", "LFA", ["10511", "10513"])
        def lane1():
            g1 = 1 if ngpu >= 2 else 0
            RC.append(run("evalx", ["--arms", "BASE", "--seed", str(a.seed + 3)], g1))
            gen_done.wait()
            if res.get("gen") != 0: return
            tail(g1, "VERB", "LFB", ["10512", "10514"])
        if ngpu >= 2:
            th = threading.Thread(target=lane0); th.start(); lane1(); th.join()
        else:
            lane0(); lane1()
        if res.get("gen") != 0: return 1
        print("phase rcs", RC, flush=True)
        return 0 if all(r == 0 for r in RC) else 1   # any failed smoke phase stops the job (run 1 ran on after GPU1 smoke OOM)

    if flow(True) != 0: print("smoke failed; stopping before the full run"); sys.stdout.flush(); os._exit(1)
    if os.environ.get("SMOKE_ONLY"): print("SMOKE_ONLY done"); sys.stdout.flush(); os._exit(0)
    flow(False); print("DONE"); sys.stdout.flush(); os._exit(0)

if __name__ == "__main__":
    main()
