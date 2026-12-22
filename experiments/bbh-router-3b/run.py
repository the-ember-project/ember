"""bbh-hybrid-swap (#90): bbh-hybrid with the two halves SWAPPED (train on the old held half, test on the old train half),
fresh gen/train/CoT seeds, gzipped outputs, vLLM check = Gen settings (abort if no vLLM).
bbh-hybrid (#81): CoT samples + label-free multi-task PAL model (gated2 recipe) mixed vote, 22 BBH tasks.
Derived from bbh-gated2 (#78): tracking-upweighting (W) vs plain (G) multi-task label-free PAL DPO, 3 seeds each, fresh gen seed.
Derived from bbh-gated (#77): ONE label-free PAL DPO model trained on the train halves of 6 BBH tasks where single-task training worked
(IN), evaluated on held-out halves of IN and of 6 other tasks never trained on (OUT, harm check). Derived from bbh-votepred/run.py."""
import argparse, gzip, json, math, os, random, re, subprocess, sys, tempfile, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
IN = ["tracking_shuffled_objects_five_objects", "tracking_shuffled_objects_seven_objects", "object_counting",
      "reasoning_about_colored_objects", "boolean_expressions", "multistep_arithmetic_two"]
OUT = ["navigate", "web_of_lies", "logical_deduction_three_objects", "date_understanding", "temporal_sequences", "penguins_in_a_table"]
NEW = ["tracking_shuffled_objects_three_objects", "logical_deduction_five_objects", "logical_deduction_seven_objects",
       "disambiguation_qa", "geometric_shapes", "hyperbaton", "movie_recommendation", "ruin_names",
       "salient_translation_error_detection", "snarks"]   # 10 never-used multiple-choice tasks (eval only)
TASKS = IN + OUT + NEW
ABBR = {}
TP = {"object_counting": "N"}   # neutral prompt for counting (bbh-palcount/colorfix), P0 elsewhere
if os.environ.get("TASKS_OVERRIDE"):   # CPU smoke tests only
    TASKS = os.environ["TASKS_OVERRIDE"].split(","); IN = [t for t in IN if t in TASKS]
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
TRACK_REP = 3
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
        for s, part in (("train", idx[:h]), ("held", idx[h:])):   # bbh-router-3b: un-swapped = bbh-hybrid held halves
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

def phase_gen(a):
    items = [x for x in load_items(a.n_per) if x[2] == "train" and x[1] in IN]
    g = Gen(a); t0 = time.time()
    pp = [g.chat(q, pal_instr(t)) for _, t, _, q, _ in items]
    pg, pgn = g(pp, 1, 0.0); ps, psn = g(pp, a.k_pal, 0.8)
    print(f"gen done {time.time()-t0:.0f}s", flush=True)
    m = 1 + a.k_pal
    texts = [t for i in range(len(items)) for t in pg[i] + ps[i]]
    with ThreadPoolExecutor(8) as ex: outs = list(ex.map(run_code, texts))
    rows = []
    for j, (uid, t, s, q, gold) in enumerate(items):
        po = outs[j * m:(j + 1) * m]
        rows.append(dict(uid=uid, task=t, q=q, gold=gold, pal_texts=pg[j] + ps[j], pal_ntok=pgn[j] + psn[j],
                         pal=[parse_pal(q, o, t) for o in po], pal_outs=[o[-80:] for o in po]))
    json.dump(rows, open(os.path.join(a.work, "gen.json"), "w"))
    with gzip.open(os.path.join(a.out, "gen_answers.jsonl.gz"), "wt") as f:
        for r in rows: f.write(json.dumps({k: r[k] for k in ("uid", "task", "gold", "pal", "pal_ntok", "pal_outs")}) + "\n")
    st = {}
    for fam in IN:
        R = [r for r in rows if r["task"] == fam]; L = [(r, label_of(r)) for r in R]; Lc = [(r, l) for r, l in L if l]
        st[fam] = dict(n=len(R), pal_sample=sum(x == r["gold"] for r in R for x in r["pal"][1:]) / max(1, sum(len(r["pal"]) - 1 for r in R)), label_cov=len(Lc) / max(1, len(R)),
                       label_prec=sum(l == r["gold"] for r, l in Lc) / max(1, len(Lc)),
                       pal_greedy=sum(r["pal"][0] == r["gold"] for r in R) / max(1, len(R)))
    json.dump(st, open(os.path.join(a.out, "gen_stats.json"), "w"), indent=1); print("gen stats", json.dumps(st), flush=True)

def build_pairs(rows, seed, tasks="all"):
    rng = random.Random(seed); P = []; st = Counter()
    for r in rows:
        if tasks in ("IN", "INW") and r["task"] not in IN: continue
        if tasks not in ("all", "IN", "INW") and r["task"] != ABBR.get(tasks, tasks): continue
        lab = label_of(r)
        if lab is None: continue
        ch = list(dict.fromkeys(t for t, x in zip(r["pal_texts"], r["pal"]) if x == lab))
        rj = list(dict.fromkeys(t for t, x in zip(r["pal_texts"], r["pal"]) if (x is not None or MINV == 1) and x != lab))   # MINV==1 only in the smoke run
        if not ch or not rj: continue
        rng.shuffle(ch); rng.shuffle(rj); fam = r["task"]
        for c, j in list(zip(ch, rj))[:4]:
            rep = TRACK_REP if (tasks == "INW" and fam.startswith("tracking")) else 1   # W arm: tracking pairs repeated
            for _ in range(rep): P.append((r["q"], c, j, r["task"]))
            st[f"{fam}_pairs"] += rep; st[f"{fam}_chosen_correct"] += lab == r["gold"]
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
    rows = json.load(open(os.path.join(a.work, "gen.json")))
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

def phase_eval(a):
    items = [it for it in load_items(a.n_per) if it[2] == "held"]
    arms = [x for x in a.eval_arms.split(",") if x.startswith("BASE") or x == "VOTE" or os.path.exists(os.path.join(a.work, f"lora_{x}"))]
    g = Gen(a, lora=True)
    for j, arm in enumerate(arms):
        t0 = time.time()
        if arm == "VOTE":
            g.set_lora(None)
            its = [it for it in items if it[1] in IN]
            outs, nt = g([g.chat(q, pal_instr(t)) for _, t, _, q, _ in its], 12, 0.8)
            flat = [o for oo in outs for o in oo]
            with ThreadPoolExecutor(8) as ex: runs = list(ex.map(run_code, flat))
            with open(os.path.join(a.out, "eval_VOTE.jsonl"), "w") as f:
                for i, (uid, t, s, q, gold) in enumerate(its):
                    A = [parse_pal(q, r, t) for r in runs[i * 12:(i + 1) * 12]]
                    f.write(json.dumps(dict(uid=uid, task=t, split=s, gold=gold, pals=A, ntok=nt[i])) + "\n")
            print(f"eval VOTE done {time.time()-t0:.0f}s", flush=True); continue
        base = arm.startswith("BASE"); g.set_lora(None if base else os.path.join(a.work, f"lora_{arm}"))
        prompts = [g.chat(q, pal_instr(t)) for _, t, _, q, _ in items]
        sel = list(range(len(items)))
        its = [items[i] for i in sel]
        outs, nt = g([prompts[i] for i in sel], 1, 0.0, lora_id=j + 1)
        so, sn = g([prompts[i] for i in sel], a.k_pals, 0.8, lora_id=j + 1)   # hybrid: greedy + k_pals samples
        K = 1 + a.k_pals
        flat = [x for o, oo in zip(outs, so) for x in o + oo]
        with ThreadPoolExecutor(8) as ex: allruns = list(ex.map(run_code, flat))
        runs = allruns[0::K]
        ans = [parse_pal(it[3], r, it[1]) for it, r in zip(its, runs)]
        with gzip.open(os.path.join(a.out, f"eval_{arm}.jsonl.gz"), "wt") as f:
            for i, ((uid, t, s, q, gold), o, n, r, x) in enumerate(zip(its, outs, nt, runs, ans)):
                pals = [parse_pal(q, rr, t) for rr in allruns[i * K:(i + 1) * K]]
                f.write(json.dumps(dict(uid=uid, task=t, split=s, gold=gold, pal=x, pals=pals, ntoks=n + sn[i], out=r[-120:], ntok=n[0],
                                        text=o[0][-700:], tails=[y[-150:] for y in so[i]])) + "\n")
        acc = sum(x == it[4] for it, x in zip(its, ans) if it[2] == "held") / max(1, sum(it[2] == "held" for it in its))
        print(f"eval {arm}: held-out PAL {acc:.4f} {time.time()-t0:.0f}s", flush=True)
        if a.backend == "hf" and not base: g.set_lora(None); del g; g = Gen(a, lora=True)

FMT = {"boolean_expressions": "True or False", "navigate": "Yes or No", "web_of_lies": "Yes or No",
       "object_counting": "a single number", "multistep_arithmetic_two": "a single number"}
def cot_instr(t):
    f = FMT.get(t, "the option letter in parentheses, e.g. (A)")
    return f"Think step by step. End with a line of the form 'So the answer is X.' where X is {f}."

NUM = r"-?\d[\d,]*(?:\.\d+)?"
def _norm(t, x, q):
    """map an answer string to the gold format; None if impossible"""
    x = x.strip().strip("*").strip()
    if t in ("boolean_expressions",):
        m = re.findall(r"\b(True|False)\b", x, re.I); return m[0].capitalize() if m else None
    if t in ("navigate", "web_of_lies"):
        m = re.findall(r"\b(Yes|No)\b", x, re.I); return m[0].capitalize() if m else None
    if t in ("object_counting", "multistep_arithmetic_two"):
        x = re.split(r"\.\s|\.$|\n", x)[0]   # first sentence of the answer clause; last number in it ("5 + 3 = 8" -> 8)
        m = re.findall(NUM, x)
        if not m: return None
        v = float(m[-1].replace(",", ""))
        if not math.isfinite(v) or v != int(v): return str(v)
        return str(int(v))
    m = re.findall(r"\(([A-R])\)", x)
    if m: return f"({m[0]})"
    m = re.match(r"^([A-R])\b", x)
    if m: return f"({m.group(1)})"
    hit = [k for k, o in options(q) if o.lower().strip(". ") and o.lower().strip(". ") in x.lower()]
    return f"({hit[0]})" if len(hit) == 1 else None

def parse_ans(text, t, q):
    """total: never raises. Last 'answer is X' wins; else last line; else (MC) last (X) in text."""
    try:
        m = re.findall(r"answer is:?\s*(.+)", text, re.I)
        for x in reversed(m):
            r = _norm(t, x[:120], q)
            if r is not None: return r
        lines = [l for l in text.strip().splitlines() if l.strip()]
        if lines:
            r = _norm(t, lines[-1][-120:], q) if t in FMT else None
            if r is not None: return r
        if t not in FMT:
            m = re.findall(r"\(([A-R])\)", text)
            return f"({m[-1]})" if m else None
        return None
    except Exception:
        return None

def phase_cot(a):
    a.max_new = a.max_new_cot
    items = [it for it in load_items(a.n_per) if it[2] == "held"]
    g = Gen(a); t0 = time.time()
    if a.nshard > 1: items = items[a.shard::a.nshard]
    pp = [g.chat(q, cot_instr(t)) for _, t, _, q, _ in items]
    if a.vote_only: return phase_cotv(a, g, items, pp)
    og, ng = g(pp, 1, 0.0)
    print(f"greedy done {time.time()-t0:.0f}s", flush=True)
    with open(os.path.join(a.out, "eval_COTG.jsonl"), "w") as f:
        for (uid, t, s, q, gold), o, n in zip(items, og, ng):
            f.write(json.dumps(dict(uid=uid, task=t, gold=gold, ans=parse_ans(o[0], t, q), ntok=n[0], text=o[0][-1500:])) + "\n")
    ov, nv = g(pp, a.k_cotv, 0.8)
    print(f"vote done {time.time()-t0:.0f}s", flush=True)
    with open(os.path.join(a.out, "eval_COTV.jsonl"), "w") as f:
        for (uid, t, s, q, gold), o, n in zip(items, ov, nv):
            f.write(json.dumps(dict(uid=uid, task=t, gold=gold, ans=[parse_ans(x, t, q) for x in o], ntok=n,
                                    tails=[x[-200:] for x in o])) + "\n")


def phase_cotv(a, g, items, pp):
    """Run 2 (#82): run 1's eval_COTV.jsonl (~7 MB) was written but not returned (file too big). Gzipped, short tails, sharded."""
    t0 = time.time(); ov, nv = g(pp, a.k_cotv, 0.8)
    print(f"vote done {time.time()-t0:.0f}s", flush=True)
    with gzip.open(os.path.join(a.out, f"eval_COTV.s{a.shard}.jsonl.gz"), "wt") as f:
        for (uid, t, s, q, gold), o, n in zip(items, ov, nv):
            f.write(json.dumps(dict(uid=uid, task=t, gold=gold, ans=[parse_ans(x, t, q) for x in o], ntok=n,
                                    tails=[x[-120:] for x in o])) + "\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all"); ap.add_argument("--backend", default="auto")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct"); ap.add_argument("--n_per", type=int, default=125)
    ap.add_argument("--k_cot", type=int, default=7); ap.add_argument("--k_pal", type=int, default=11); ap.add_argument("--max_new", type=int, default=512)
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--seed", type=int, default=9111)
    ap.add_argument("--beta", type=float, default=0.1); ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--mb", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=896); ap.add_argument("--train_seed", type=int, default=6201); ap.add_argument("--name", default="S1"); ap.add_argument("--train_tasks", default="all")
    ap.add_argument("--eval_arms", default="BASE"); ap.add_argument("--k_pals", type=int, default=2); ap.add_argument("--k_cotv", type=int, default=10); ap.add_argument("--max_new_cot", type=int, default=1024); ap.add_argument("--work", default="/tmp/bbhhy"); ap.add_argument("--vote_only", type=int, default=0); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--out", default=HERE)
    a = ap.parse_args(); os.makedirs(a.work, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    if a.phase != "all":   # hard-exit either way (vLLM shutdown hangs, m3-stack run 1)
        rc = 0
        try: {"gen": phase_gen, "train": phase_train, "eval": phase_eval, "cot": phase_cot}[a.phase](a)
        except BaseException:
            import traceback; traceback.print_exc(); rc = 1
        sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)
    T0 = time.time(); LIMIT = float(os.environ.get("JOB_MIN", "170")) * 60
    if a.backend == "auto":
        a.backend = "hf"
        try:
            try: import vllm, peft
            except ImportError: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "peft"], timeout=1200, check=True)
            try: import cutlass   # bbh-strategy-pilot run 1: vLLM 0.34 warmup imports cutlass, missing on Kaggle
            except Exception: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nvidia-cutlass-dsl"], timeout=600, check=False)
            subprocess.run([sys.executable, "-c", "from vllm import LLM, SamplingParams; "
                            f"l=LLM('{a.model}', dtype='half', max_model_len=2048, gpu_memory_utilization=0.85, enable_lora=True, max_lora_rank=16, max_loras=1); "
                            "print('VLLM_OK', l.generate(['2+2='], SamplingParams(max_tokens=8))[0].outputs[0].text)"], timeout=900, check=True)
            a.backend = "vllm"
        except Exception as e:
            print("vLLM unavailable:", repr(e)[:300], flush=True)
            if not os.environ.get("ALLOW_HF"): print("ABORT: no vLLM (HF too slow for the full run)"); sys.stdout.flush(); os._exit(2)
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
        g1 = 1 if ngpu >= 2 else 0
        pc = run("cot", ["--seed", str(a.seed + 1), "--vote_only", "1"] + (["--k_cotv", "2", "--max_new_cot", "256"] if sm else []), gpu=g1, wait=(g1 == 0))
        rc = run("gen", ["--seed", str(a.seed)], gpu=0)
        if rc != 0: rc = run("gen", ["--seed", str(a.seed)], gpu=0)   # one retry (transient hub errors)
        if rc != 0: return 1
        TR = [("G1", 9121, "IN"), ("G2", 9122, "IN")]
        def trn(nm, ts, tt, gpu, wait): return run("train", ["--name", nm, "--train_seed", str(ts), "--train_tasks", tt], gpu=gpu, wait=wait)
        if ngpu >= 2:
            p1 = trn(*TR[0], 0, False)   # G1 trains on GPU0 while CoT sampling finishes on GPU1
            if finish(pc, "cot") != 0: run("cot", ["--seed", str(a.seed + 1), "--vote_only", "1"] + (["--k_cotv", "2", "--max_new_cot", "256"] if sm else []), gpu=1)
            trn(*TR[1], 1, True); finish(p1, "train G1")
            p3 = run("eval", ["--eval_arms", "G2", "--seed", str(a.seed + 3)], gpu=1, wait=False)
            run("eval", ["--eval_arms", "BASE,G1", "--seed", str(a.seed + 2)], gpu=0); finish(p3, "eval G2")
        else:
            for x in TR: trn(*x, 0, True)
            run("eval", ["--eval_arms", "BASE,G1,G2", "--seed", str(a.seed + 2)], gpu=0)
        return 0

    if os.environ.get("COTV_ONLY"):   # run 2 (#82): regenerate only the CoT maj@10 samples, one shard per GPU
        def cv(sm):
            out = (a.work + "_smoke_out") if sm else a.out; os.makedirs(out, exist_ok=True); n = max(1, min(ngpu, 2)); ps = []
            for i in range(n):
                e = dict(os.environ); e["MASTER_PORT"] = str(29500 + i)
                if ngpu: e["CUDA_VISIBLE_DEVICES"] = str(i)
                ex = ["--k_cotv", "2", "--max_new_cot", "256", "--n_per", "2"] if sm else ["--n_per", str(a.n_per)]
                ps.append(subprocess.Popen(me + ["--phase", "cot", "--vote_only", "1", "--shard", str(i), "--nshard", str(n),
                                                 "--seed", str(a.seed + 1), "--out", out, "--work", a.work] + ex, env=e))
            rcs = []
            for p in ps:
                try: rcs.append(p.wait(timeout=1500 if sm else max(600, LIMIT - (time.time() - T0))))
                except subprocess.TimeoutExpired: p.kill(); rcs.append(-9)
            print(f"{'SMOKE ' if sm else ''}COTV rcs={rcs} (total {(time.time()-T0)/60:.0f} min)", flush=True); return max(rcs)
        if cv(True) != 0: print("smoke failed"); sys.stdout.flush(); os._exit(1)
        rc = cv(False); print("DONE", rc); sys.stdout.flush(); os._exit(0)
    if flow(True) != 0: print("smoke failed; stopping before the full run"); sys.stdout.flush(); os._exit(1)
    if os.environ.get("SMOKE_ONLY"): print("SMOKE_ONLY done"); sys.stdout.flush(); os._exit(0)
    flow(False); print("DONE"); sys.stdout.flush(); os._exit(0)

if __name__ == "__main__":
    main()
