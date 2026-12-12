"""bbh-diverse (#74): does restoring sampling diversity let a 2nd label-free round add? object_counting (N prompt), bbh-iter3's
halves, 4 chains: R1 = DPO on BASE's own-vote pairs; merged R1 resampled on the train half at T=0.8 (R2a, control) and T=1.2 (R2h),
same seeds; DPO (reference R1) on each. Held-out votes of R1 at both temperatures (VOTE1a/VOTE1h).
bbh-iter3 (#73): object_counting only (N prompt), SWAPPED halves (bbh-iter's held-out half is now the training half and vice
versa), 4 chains x 3 label-free rounds (R1 from BASE, R2 from merged R1, R3 from merged R1+R2), own held-out votes VOTE0/1/2.
Derived from bbh-iter/run.py (original docstring follows).
bbh-iter: does label-free PAL DPO compound over 2 rounds on BBH (M6 on a second task family), and does round 2 land at
round 1's own held-out vote (the bbh-votegap rule)? Per task (object_counting with the neutral N prompt; colored_objects with P0
and the fixed number-word parser), 2 chains: R1 = DPO on BASE's own-vote pairs; L = R1 recipe with 2x epochs (data/step-matched
1-round control); R2 = merge R1, resample R1 on the same train items, DPO on R1's own-vote pairs (reference = R1).
Derived from bbh-colorfix/run.py."""
import argparse, gzip, json, math, os, random, re, subprocess, sys, tempfile, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = ["object_counting"]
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
         "object_counting": "print only the final number"}.get(t)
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
        if task == "object_counting":
            n = re.findall(r"-?\d+(?:\.\d+)?", last)
            if len(n) != 1: return None
            v = float(n[0])
            return str(int(v)) if math.isfinite(v) and v == int(v) else None
        if task in ("navigate", "web_of_lies"):
            l = last.lower()
            return "Yes" if l in ("yes", "true") else "No" if l in ("no", "false") else None
        opts = options(q)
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
        for s, part in (("held", idx[:h]), ("train", idx[h:])):   # bbh-iter3: halves swapped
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
    items = [x for x in load_items(a.n_per) if x[2] == "train" and (a.gen_tasks == "all" or x[1] in [ABBR.get(z, z) for z in a.gen_tasks.split("+")])]
    g = Gen(a); t0 = time.time(); tag = a.gen_file.replace(".json", "")
    pp = [g.chat(q, pal_instr(t)) for _, t, _, q, _ in items]
    pg, pgn = g(pp, 1, 0.0); ps, psn = g(pp, a.k_pal, a.gen_temp)
    print(f"gen done {time.time()-t0:.0f}s", flush=True)
    m = 1 + a.k_pal
    texts = [t for i in range(len(items)) for t in pg[i] + ps[i]]
    with ThreadPoolExecutor(8) as ex: outs = list(ex.map(run_code, texts))
    rows = []
    for j, (uid, t, s, q, gold) in enumerate(items):
        po = outs[j * m:(j + 1) * m]
        rows.append(dict(uid=uid, task=t, q=q, gold=gold, pal_texts=pg[j] + ps[j], pal_ntok=pgn[j] + psn[j],
                         pal=[parse_pal(q, o, t) for o in po], pal_outs=[o[-80:] for o in po]))
    json.dump(rows, open(os.path.join(a.work, a.gen_file), "w"))
    with gzip.open(os.path.join(a.out, f"{tag}_answers.jsonl.gz"), "wt") as f:
        for r in rows: f.write(json.dumps({k: r[k] for k in ("uid", "task", "gold", "pal", "pal_ntok", "pal_outs")}) + "\n")
    st = {}
    for fam in TASKS:
        R = [r for r in rows if r["task"] == fam]; L = [(r, label_of(r)) for r in R]; Lc = [(r, l) for r, l in L if l]
        st[fam] = dict(n=len(R), pal_sample=sum(x == r["gold"] for r in R for x in r["pal"][1:]) / max(1, sum(len(r["pal"]) - 1 for r in R)), label_cov=len(Lc) / max(1, len(R)),
                       label_prec=sum(l == r["gold"] for r, l in Lc) / max(1, len(Lc)),
                       pal_greedy=sum(r["pal"][0] == r["gold"] for r in R) / max(1, len(R)),
                       pal_vote=sum(plur(r["pal"][1:]) == r["gold"] for r in R) / max(1, len(R)))
    json.dump(st, open(os.path.join(a.out, f"{tag}_stats.json"), "w"), indent=1); print("gen stats", json.dumps(st), flush=True)

def build_pairs(rows, seed, tasks="all"):
    rng = random.Random(seed); P = []; st = Counter()
    for r in rows:
        if tasks != "all" and r["task"] != ABBR.get(tasks, tasks): continue
        lab = label_of(r)
        if lab is None: continue
        ch = list(dict.fromkeys(t for t, x in zip(r["pal_texts"], r["pal"]) if x == lab))
        rj = list(dict.fromkeys(t for t, x in zip(r["pal_texts"], r["pal"]) if (x is not None or MINV == 1) and x != lab))   # MINV==1 only in the smoke run
        if not ch or not rj: continue
        rng.shuffle(ch); rng.shuffle(rj); fam = r["task"]
        for c, j in list(zip(ch, rj))[:4]:
            P.append((r["q"], c, j, r["task"])); st[f"{fam}_pairs"] += 1; st[f"{fam}_chosen_correct"] += lab == r["gold"]
        st[f"{fam}_q"] += 1; st[f"{fam}_q_label_correct"] += lab == r["gold"]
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
    rows = json.load(open(os.path.join(a.work, a.gen_file)))
    data_, stats = build_pairs(rows, a.train_seed, a.train_tasks)
    cuda = torch.cuda.is_available(); dev = "cuda" if cuda else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    def enc(q, t, task):
        msgs = [{"role": "user", "content": q + "\n\n" + pal_instr(task)}]
        pr = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": t}], tokenize=False)
        pi, fi = tok(pr)["input_ids"], tok(full)["input_ids"][:a.max_len]
        return fi, [-100] * len(pi) + fi[len(pi):]
    data = [(enc(q, c, tk), enc(q, j, tk)) for q, c, j, tk in data_]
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
    log = dict(stats=stats, train_tasks=a.train_tasks, train_seed=a.train_seed, steps=step, total=total, secs=round(time.time() - t0),
               first=[round(sum(x[k] for x in h0) / len(h0), 4) for k in range(4)], last=[round(sum(x[k] for x in h1) / len(h1), 4) for k in range(4)])
    json.dump(log, open(os.path.join(a.out, f"train_log_{a.name}.json"), "w"), indent=1)
    print(f"trained {a.name}: {json.dumps(log)} (dpo, nll, pair-acc, logratio margin)", flush=True)

def phase_merge(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    try:
        import peft.import_utils as _iu, peft.tuners.lora.torchao as _lt
        _iu.is_torchao_available = lambda: False; _lt.is_torchao_available = lambda: False
    except Exception as e: print("torchao patch skipped:", e, flush=True)
    m = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
    m = PeftModel.from_pretrained(m, os.path.join(a.work, f"lora_{a.name}")).merge_and_unload()
    d = os.path.join(a.work, f"merged_{a.name}"); m.save_pretrained(d); AutoTokenizer.from_pretrained(a.model).save_pretrained(d)
    print("merged", d, flush=True)

def phase_eval(a):
    """--eval_spec "OUT:KIND[:LORA]" comma list. KIND: base_P0 / base_N (base model, that prompt, all items of --eval_task),
    self (greedy, task prompt, no LoRA), vote (12 samples T=0.8, held only), lora (greedy with work/lora_LORA on --model)."""
    items = [it for it in load_items(a.n_per) if a.eval_task == "all" or it[1] == ABBR.get(a.eval_task, a.eval_task)]
    spec = [x.split(":") for x in a.eval_spec.split(",") if x]
    spec = [x for x in spec if x[1] != "lora" or os.path.exists(os.path.join(a.work, f"lora_{x[2]}"))]
    g = Gen(a, lora=any(x[1] == "lora" for x in spec))
    for j, x in enumerate(spec):
        out, kind = x[0], x[1]; t0 = time.time()
        if kind == "vote":
            g.set_lora(None)
            its = [it for it in items if it[2] == "held"]
            vt = float(x[2]) if len(x) > 2 else 0.8
            outs, nt = g([g.chat(q, pal_instr(t)) for _, t, _, q, _ in its], 12, vt)
            flat = [o for oo in outs for o in oo]
            with ThreadPoolExecutor(8) as ex: runs = list(ex.map(run_code, flat))
            with open(os.path.join(a.out, f"eval_{out}.jsonl"), "w") as f:
                for i, (uid, t, s, q, gold) in enumerate(its):
                    A = [parse_pal(q, r, t) for r in runs[i * 12:(i + 1) * 12]]
                    f.write(json.dumps(dict(uid=uid, task=t, split=s, gold=gold, pals=A, pal=plur(A), ntok=max(nt[i]))) + "\n")
            print(f"eval {out} (vote) done {time.time()-t0:.0f}s", flush=True); continue
        g.set_lora(os.path.join(a.work, f"lora_{x[2]}") if kind == "lora" else None)
        p = kind.split("_")[1] if kind.startswith("base") else None
        prompts = [g.chat(q, pal_instr(t, p)) for _, t, _, q, _ in items]
        outs, nt = g(prompts, 1, 0.0, lora_id=j + 1)
        with ThreadPoolExecutor(8) as ex: runs = list(ex.map(run_code, [o[0] for o in outs]))
        ans = [parse_pal(it[3], r, it[1]) for it, r in zip(items, runs)]
        with open(os.path.join(a.out, f"eval_{out}.jsonl"), "w") as f:
            for (uid, t, s, q, gold), o, n, r, y in zip(items, outs, nt, runs, ans):
                f.write(json.dumps(dict(uid=uid, task=t, split=s, gold=gold, pal=y, out=r[-120:], ntok=n[0], text=o[0][-1500:])) + "\n")
        acc = sum(y == it[4] for it, y in zip(items, ans) if it[2] == "held") / max(1, sum(it[2] == "held" for it in items))
        print(f"eval {out}: held-out PAL {acc:.4f} {time.time()-t0:.0f}s", flush=True)
        if a.backend == "hf" and kind == "lora": g.set_lora(None); del g; g = Gen(a, lora=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all"); ap.add_argument("--backend", default="auto")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct"); ap.add_argument("--n_per", type=int, default=125)
    ap.add_argument("--k_cot", type=int, default=7); ap.add_argument("--k_pal", type=int, default=11); ap.add_argument("--max_new", type=int, default=512)
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--seed", type=int, default=7401); ap.add_argument("--gen_temp", type=float, default=0.8)
    ap.add_argument("--beta", type=float, default=0.1); ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--mb", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=896); ap.add_argument("--train_seed", type=int, default=6201); ap.add_argument("--name", default="S1"); ap.add_argument("--train_tasks", default="all")
    ap.add_argument("--eval_spec", default="BASE_P0:base_P0"); ap.add_argument("--eval_task", default="all")
    ap.add_argument("--gen_file", default="gen0.json"); ap.add_argument("--gen_tasks", default="all"); ap.add_argument("--work", default="/tmp/bbhdiverse"); ap.add_argument("--out", default=HERE)
    a = ap.parse_args(); os.makedirs(a.work, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    if a.phase != "all":   # hard-exit either way (vLLM shutdown hangs, m3-stack run 1)
        rc = 0
        try: {"gen": phase_gen, "train": phase_train, "eval": phase_eval, "merge": phase_merge}[a.phase](a)
        except BaseException:
            import traceback; traceback.print_exc(); rc = 1
        sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)
    T0 = time.time(); LIMIT = float(os.environ.get("JOB_MIN", "135")) * 60
    if a.backend == "auto":
        a.backend = "hf"
        try:
            try: import vllm, peft
            except ImportError: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "peft"], timeout=1200, check=True)
            try: import cutlass   # bbh-strategy-pilot run 1: vLLM 0.34 warmup imports cutlass, missing on Kaggle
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
    me = [sys.executable, os.path.abspath(__file__), "--backend", a.backend, "--model", a.model]

    def flow(sm):
        w = a.work + ("_smoke" if sm else ""); out = (a.work + "_smoke_out") if sm else a.out; os.makedirs(out, exist_ok=True)
        C = ["--work", w, "--out", out, "--n_per", "2" if sm else str(a.n_per)] + (["--max_new", "320", "--max_len", "700", "--k_pal", "5"] if sm else [])
        env = dict(os.environ, MINV="1") if sm else dict(os.environ)
        def run(ph, ex, gpu=None, wait=True):
            e = dict(env); e["MASTER_PORT"] = str(29500 + (gpu or 0))
            if gpu is not None and ngpu: e["CUDA_VISIBLE_DEVICES"] = str(gpu)
            p = subprocess.Popen(me + ["--phase", ph] + C + ex, env=e)
            return p if not wait else finish(p, ph)
        def finish(p, ph):
            try: rc = p.wait(timeout=1500 if sm else max(600, LIMIT - (time.time() - T0)))
            except subprocess.TimeoutExpired: p.kill(); rc = -9
            print(f"{'SMOKE ' if sm else ''}PHASE {ph} rc={rc} (total {(time.time()-T0)/60:.0f} min)", flush=True); return rc
        G0 = ["--seed", str(a.seed), "--gen_file", "gen0.json"]
        rc = run("gen", G0, gpu=0)
        if rc != 0: rc = run("gen", G0, gpu=0)   # one retry (transient hub errors)
        if rc != 0: return 1
        import shutil
        def chain(c, task, ts, gpu):
            T = ["--train_tasks", task]
            run("train", ["--name", c + "R1", "--train_seed", str(ts), "--gen_file", "gen0.json"] + T, gpu=gpu)
            if run("merge", ["--model", a.model, "--name", f"{c}R1"], gpu=gpu) != 0: return
            md = os.path.join(w, f"merged_{c}R1"); M = ["--model", md]
            for tag, temp in (("a", "0.8"), ("h", "1.2")):   # round-2 sampling temperature: a = control, h = diversity-restoring
                gk = M + ["--seed", str(ts + 100), "--gen_file", f"gen_{c}R1{tag}.json", "--gen_tasks", task, "--gen_temp", temp]
                if run("gen", gk, gpu=gpu) != 0: run("gen", gk, gpu=gpu)
                run("train", M + ["--name", f"{c}R2{tag}", "--train_seed", str(ts + 150), "--gen_file", f"gen_{c}R1{tag}.json"] + T, gpu=gpu)
            spec = f"{c}R1:self,{c}R2a:lora:{c}R2a,{c}R2h:lora:{c}R2h,{c}VOTE1a:vote:0.8,{c}VOTE1h:vote:1.2"
            run("eval", M + ["--eval_task", task, "--eval_spec", spec], gpu=gpu)
            shutil.rmtree(md, ignore_errors=True)
        CH = [("C1", "N", 7411, 0), ("C2", "N", 7412, 0), ("C3", "N", 7413, 1), ("C4", "N", 7414, 1)]
        if sm: CH = [CH[0]]   # smoke: one chain
        if ngpu >= 2:
            import threading
            def lane(xs, gpu):
                for x in xs: chain(*x[:3], gpu)
            h = (len(CH) + 1) // 2; th = threading.Thread(target=lane, args=(CH[:h], 0)); th.start(); lane(CH[h:], 1); th.join()
        else:
            for x in CH: chain(*x[:3], 0)
        run("eval", ["--eval_spec", "BASE_N:base_N,VOTE0:vote"], gpu=0)
        return 0

    if flow(True) != 0: print("smoke failed; stopping before the full run"); sys.stdout.flush(); os._exit(1)
    if os.environ.get("SMOKE_ONLY"): print("SMOKE_ONLY done"); sys.stdout.flush(); os._exit(0)
    flow(False); print("DONE"); sys.stdout.flush(); os._exit(0)

if __name__ == "__main__":
    main()
