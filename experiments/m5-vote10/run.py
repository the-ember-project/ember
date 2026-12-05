"""m5-vote10 (copy of m5-stop/run.py: fresh gen/train/mix seeds, MIX_KP=8 PAL samples, per-sample token counts in mix rows). m5-stop: (copy of m3-dual run.py). m3-dual (copy of m3-iter-stop/run.py: + PAL program texts saved in gen, PAL pair builder (chosen = program whose executed answer = own CoT+PAL vote, rejected = other programs), --variant DUAL trains CoT+PAL pairs together, --fmt pal greedy eval; driver = stopped CoT-only control C vs stopped dual D, test greedy CoT / greedy PAL / mix7). m3-iter-stop (copy of m3-dpo-ckpt/run.py: + gen --q_off, train --max_steps, merge phase for a picked LoRA; driver = M6 chain with label-free checkpoint picks: round 1 on half the q, round 2 from the merged pick on the other half, 1-round control on all q). m3-dpo-ckpt (copy of m3-dpo-sampo/run.py: + --holdout monitor q excluded from pairs, --ckpt_every LoRA checkpoints, monitor eval split with self-vote labels; driver = 2 plain seeds at full data, every checkpoint on monitor + test). m3-dpo-sampo (copy of m3-dpo-len2/run.py: + LM length-matched pair builder, per-arm pair cap; driver = SamPO x2 + LM + PLAIN at full data). m3-dpo-len2 (copy of m3-dpo-len/run.py: + --loss sampo = SamPO length down-sampled DPO margin (Lu et al. 2406.10957); driven by lab.py on 2 Kaggle T4s). m3-dpo-len (copy of m3-dpo-reg/run.py: + per-sample token counts in gen, LEN pair builder = shortest finished correct sample as chosen vs a wrong sample at least as long; driver = PLAIN vs LEN at full data). m3-dpo-reg (copy of m3-dpo-data/run.py: + --cap_like (pair count matched to the first N q), driver = steps-/lr-matched data arms; mix phase dropped). m3-dpo-data (copy of m3-soup-anchor/run.py: + --q_lim train subset, --soup_name, mix7 phase from m3-dpo-label; driver = data-scaling arms). m3-soup-anchor (copy of m3-dpo-rep/run.py: + anchor variant, rank-64 concatenated seed soup, arm-list eval, time guard). m3-dpo-rep (copy of m3-stack/run.py with --train_seed, per-work smoke dirs, test-eval-only steps). m3-stack (copy of m3-dpo3/run.py + g3 phase; trains MIXR only). Original doc: M3 run 3: label-free DPO (CoT+PAL vote picks chosen/rejected CoT) on Kaggle GPU. Driver: `python run.py` runs phases in subprocesses
(so vLLM frees GPU memory between phases). See README for design. Smoke test on CPU:
`python run.py --phase gen --model Qwen/Qwen2.5-0.5B-Instruct --n_train 4 --backend hf --max_new 64 --k_cot 3 --k_pal 1` etc.
"""
import argparse, gzip, json, math, os, random, re, subprocess, sys, tempfile, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
SYS_COT = ("You are a careful math solver. Reason step by step, then give the final "
           "answer on its own line in the form '#### <number>'.")
SYS_PAL = ("You are a careful math solver. Write a short Python program that computes the answer to the "
           "problem. Use clear variable names and comments for each step. Store the final numeric answer "
           "in a variable named `answer` and end with `print(answer)`. Output only the code in one "
           "```python block.")
ARMS = ["MIXR", "COT", "LEN", "LM", "PAL"]
TRUNC = 500   # m3-dpo-len: a sample with >= TRUNC tokens (re-tokenised) counts as truncated (max_new 512; margin for re-tokenisation)
MINV = int(os.environ.get("MIXR_MINV", "5"))            # smoke tests only lower these
ANC_PAL = int(os.environ.get("ANCHOR_MIN_PAL", "3"))

def extract(text):  # identical to gsm8k-baseline/eval.py
    m = re.findall(r"####\s*\$?(-?[\d,]*\.?\d+)", text)
    if m: s = m[-1]
    else:
        nums = re.findall(r"-?[\d,]*\.?\d+", text)
        if not nums: return None
        s = nums[-1]
    try: return float(s.replace(",", ""))
    except ValueError: return None

def run_code(text, timeout=10):  # identical logic to gsm8k-pal/pal.py
    m = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    code = m[0] if m else text
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code); path = f.name
    try:
        p = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=timeout)
        out = p.stdout.strip()
    except subprocess.TimeoutExpired:
        out = ""
    os.unlink(path)
    nums = re.findall(r"-?\d[\d,]*\.?\d*(?:e-?\d+)?", out)
    try: return float(nums[-1].replace(",", "")) if nums else None
    except ValueError: return None

def same(a, b): return a is not None and b is not None and abs(a - b) < 1e-6
def key(v): return None if v is None else round(v, 6)

def gold_of(ans): return float(ans.split("####")[-1].strip().replace(",", ""))

def load_gsm8k(split):
    from huggingface_hub import hf_hub_download
    import pandas as pd
    return pd.read_parquet(hf_hub_download("openai/gsm8k", f"main/{split}-00000-of-00001.parquet", repo_type="dataset"))

def sign_p(f, b):
    n = f + b
    if n == 0: return 1.0
    k = min(f, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)

# ---------------- generation backends ----------------
class Gen:
    def __init__(self, a, lora_paths=None):
        self.a = a
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
        if a.backend == "vllm":
            from vllm import LLM
            kw = dict(enable_lora=True, max_lora_rank=64, max_loras=1) if lora_paths else {}
            self.llm = LLM(a.model, dtype="half", gpu_memory_utilization=0.85, max_model_len=2048, seed=a.seed, **kw)
        else:
            import torch
            from transformers import AutoModelForCausalLM
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            self.dev = dev
            self.base = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev)
            self.model = self.base

    def set_lora(self, path):
        if self.a.backend == "vllm": self.lora = path; return
        from peft import PeftModel
        self.model = PeftModel.from_pretrained(self.base, path).merge_and_unload() if path else self.base

    def chat(self, sys_, q):
        return self.tok.apply_chat_template([{"role": "system", "content": sys_}, {"role": "user", "content": q}],
                                            tokenize=False, add_generation_prompt=True)

    def __call__(self, prompts, n, temp, lora_id=0):
        a = self.a
        if a.backend == "vllm":
            from vllm import SamplingParams
            sp = SamplingParams(n=n, temperature=temp, max_tokens=a.max_new)
            kw = {}
            if getattr(self, "lora", None):
                from vllm.lora.request import LoRARequest
                kw["lora_request"] = LoRARequest(f"a{lora_id}", lora_id, self.lora)
            outs = self.llm.generate(prompts, sp, **kw)
            return [[c.text for c in o.outputs] for o in outs], sum(len(c.token_ids) for o in outs for c in o.outputs)
        import torch
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        res, ntok = [None] * len(prompts), 0
        bs = max(1, a.bs // n)
        for s in range(0, len(order), bs):
            ids = order[s:s + bs]
            enc = self.tok([prompts[i] for i in ids], return_tensors="pt", padding=True).to(self.dev)
            kw = dict(do_sample=True, temperature=temp, top_p=1.0) if temp > 0 else dict(do_sample=False)
            with torch.no_grad():
                o = self.model.generate(**enc, max_new_tokens=a.max_new, num_return_sequences=n,
                                        pad_token_id=self.tok.eos_token_id, **kw)
            o = o[:, enc["input_ids"].shape[1]:]
            texts = self.tok.batch_decode(o, skip_special_tokens=True)
            ntok += int((o != self.tok.eos_token_id).sum())
            for j, i in enumerate(ids): res[i] = texts[j * n:(j + 1) * n]
        return res, ntok

# ---------------- phases ----------------
BBH_COT = ("Think step by step, keeping track of the full state after every step. "
           "End with a line of the form 'So the answer is X.' where X is the option letter in parentheses, e.g. (A).")

def parse_bbh(text):  # identical to bbh-mixvote2 parse_cot (mc branch)
    m = re.findall(r"answer is:?\s*\**\s*\(?([A-G])\)?(?![a-zA-Z])", text)
    if m: return f"({m[-1]})"
    m = re.findall(r"\(([A-G])\)", text)
    return f"({m[-1]})" if m else None

def phase_gen(a):
    df = load_gsm8k("train")
    idx = list(range(len(df))); random.Random(2029).shuffle(idx); idx = idx[a.q_off:a.n_train]  # m3-iter-stop: q_off
    qs = [df.question[i] for i in idx]
    g = Gen(a); t0 = time.time()
    cp = [g.chat(SYS_COT, q) for q in qs]; pp = [g.chat(SYS_PAL, q) for q in qs]
    cg, n1 = g(cp, 1, 0.0); cs, n2 = g(cp, a.k_cot, 0.8)
    print(f"cot gen done {time.time()-t0:.0f}s tok={n1+n2}", flush=True)
    pg, n3 = g(pp, 1, 0.0); ps, n4 = g(pp, a.k_pal, 0.8)
    print(f"pal gen done {time.time()-t0:.0f}s tok={n3+n4}", flush=True)
    pal_texts = [t for i in range(len(qs)) for t in pg[i] + ps[i]]
    with ThreadPoolExecutor(8) as ex: pal_ans = list(ex.map(run_code, pal_texts))
    m = 1 + a.k_pal; rows = []
    for j, i in enumerate(idx):
        ct = cg[j] + cs[j]
        rows.append(dict(idx=i, gold=gold_of(df.answer[i]), cot_texts=ct, cot=[extract(t) for t in ct],
                         cot_ntok=[len(g.tok(t)["input_ids"]) for t in ct], pal=pal_ans[j * m:(j + 1) * m], pal_texts=pg[j] + ps[j]))
    json.dump(rows, open(os.path.join(a.work, "gen.json"), "w"))
    with gzip.open(os.path.join(a.out, f"gen_answers_{os.path.basename(a.work)}.jsonl.gz"), "wt") as f:
        for r in rows: f.write(json.dumps({k: r[k] for k in ("idx", "gold", "cot", "cot_ntok", "pal")}) + "\n")
    print(f"gen phase {time.time()-t0:.0f}s tokens={n1+n2+n3+n4}", flush=True)

def label_of(arm, r):
    ca, pa = r["cot"], r["pal"]
    if arm == "GOLD": return r["gold"]
    if arm == "COT":
        c = Counter(key(x) for x in ca if x is not None)
        if not c: return None
        lab, v = c.most_common(1)[0]
        return lab if v >= MINV else None                   # >=5 of 8 CoT
    c = Counter(key(x) for x in ca + pa if x is not None)
    if not c: return None
    lab, v = c.most_common(1)[0]                            # MIXR: plurality >=5 of 13, both formats present
    return lab if v >= MINV and (MINV < 5 or (any(same(x, lab) for x in ca) and any(same(x, lab) for x in pa))) else None  # MINV<5: smoke only

def build_pairs(rows, cap, seed=2029):
    rng = random.Random(seed); sets = {k: [] for k in ARMS}; stats = {}
    for arm in ARMS:
        nq = correct = 0
        for r in rows:
            lab = label_of("MIXR" if arm in ("LEN", "PAL") else arm, r)
            if lab is None: continue
            if arm == "PAL":   # m3-dual: PAL programs; chosen = executed answer equals the vote label, rejected = any other (incl. crash)
                ch = list(dict.fromkeys(t for t, x in zip(r["pal_texts"], r["pal"]) if same(x, lab)))
                rj = list(dict.fromkeys(t for t, x in zip(r["pal_texts"], r["pal"]) if not same(x, lab)))
                if not ch or not rj: continue
                nq += 1; correct += same(lab, r["gold"])
                rng.shuffle(ch); rng.shuffle(rj)
                sets[arm] += [(r["idx"], c, j) for c, j in list(zip(ch, rj))[:2]]
                continue
            if arm == "LM":   # m3-dpo-sampo: length-matched pairs (finished chosen vs a wrong sample within 15% of its length)
                its = list({t: (t, x, n) for t, x, n in zip(r["cot_texts"], r["cot"], r["cot_ntok"])}.values())
                rng.shuffle(its)
                chs = [u for u in its if same(u[1], lab) and u[2] < TRUNC]
                rjs = [u for u in its if not same(u[1], lab) and u[2] < TRUNC]
                used, got = set(), 0
                for c in chs:
                    if got == 2: break
                    el = [u for u in rjs if u[0] not in used and abs(u[2] - c[2]) <= 0.15 * max(u[2], c[2])]
                    if not el: continue
                    j = min(el, key=lambda u: abs(u[2] - c[2])); used.add(j[0]); sets[arm].append((r["idx"], c[0], j[0])); got += 1
                if got: nq += 1; correct += same(lab, r["gold"])
                continue
            if arm == "LEN":   # m3-dpo-len: shortest finished correct samples as chosen, each vs a wrong sample >= as long
                its = list({t: (t, x, n) for t, x, n in zip(r["cot_texts"], r["cot"], r["cot_ntok"])}.values())
                rng.shuffle(its)
                chs = sorted([u for u in its if same(u[1], lab) and u[2] < TRUNC], key=lambda u: u[2])
                rjs = [u for u in its if not same(u[1], lab)]
                if not chs or not rjs: continue
                used, got = set(), 0
                for c in chs[:2]:
                    el = [u for u in rjs if u[2] >= c[2] and u[0] not in used]
                    if not el: continue
                    j = rng.choice(el); used.add(j[0]); sets[arm].append((r["idx"], c[0], j[0])); got += 1
                if got: nq += 1; correct += same(lab, r["gold"])
                continue
            ch = list(dict.fromkeys(t for t, x in zip(r["cot_texts"], r["cot"]) if same(x, lab)))
            rj = list(dict.fromkeys(t for t, x in zip(r["cot_texts"], r["cot"]) if not same(x, lab)))
            if not ch or not rj: continue
            nq += 1; correct += same(lab, r["gold"])
            rng.shuffle(ch); rng.shuffle(rj)
            sets[arm] += [(r["idx"], c, j) for c, j in list(zip(ch, rj))[:2]]
        stats[arm] = dict(pair_questions=nq, label_precision_on_pair_q=correct / max(1, nq), pairs=len(sets[arm]),
                          chosen_correct=None if arm == "PAL" else sum(same(extract(c), gm) for (i, c, j) in sets[arm] for gm in [gold_map[i]]) / max(1, len(sets[arm])))
    ntk = {}
    for r in rows:
        for t, n in zip(r["cot_texts"], r["cot_ntok"]): ntk[t] = n
    P = sets["PAL"]
    if P: stats["PAL"].update(chosen_chars=sum(len(c) for _, c, _ in P) / len(P), rejected_chars=sum(len(j) for _, _, j in P) / len(P),
                              chosen_longer=sum(len(c) > len(j) for _, c, j in P) / len(P))
    for arm in [x for x in ARMS if x != "PAL"]:   # m3-dpo-len: length profile of each arm's pairs (before subsampling)
        P = sets[arm]
        if P:
            stats[arm].update(chosen_ntok=sum(ntk[c] for _, c, _ in P) / len(P), rejected_ntok=sum(ntk[j] for _, _, j in P) / len(P),
                              chosen_trunc=sum(ntk[c] >= TRUNC for _, c, _ in P) / len(P), rejected_trunc=sum(ntk[j] >= TRUNC for _, _, j in P) / len(P),
                              chosen_longer=sum(ntk[c] > ntk[j] for _, c, j in P) / len(P))
    # m3-dpo-sampo: each arm subsampled to min(cap, its own pair count) (no longer the common minimum over builders)
    for arm in ARMS: sets[arm] = rng.sample(sets[arm], min(cap, len(sets[arm]))); stats[arm]["E"] = len(sets[arm])
    stats["E"] = min(len(v) for v in sets.values())
    return sets, stats

def seq_logp(model, ids, att, lab):
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
    tgt = lab[:, 1:]; mask = tgt != -100
    lp = torch.gather(logits.log_softmax(-1), 2, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (lp * mask).sum(-1), mask.sum(-1)

def seq_tok(model, ids, att, lab):  # m3-dpo-len2: per-token log-probs (masked) for SamPO
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
    tgt = lab[:, 1:]; mask = tgt != -100
    lp = torch.gather(logits.log_softmax(-1), 2, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return lp * mask, mask

def sampo_sum(r, m, T):  # sum of T randomly chosen valid per-token log-ratios (all of them when T = #valid)
    sc = torch.rand(m.shape, device=m.device).masked_fill(~m, -1.0)
    return r[sc.topk(int(T)).indices].sum()

def phase_train(a):
    global torch, gold_map
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    try:
        import peft.import_utils as _iu, peft.tuners.lora.torchao as _lt
        _iu.is_torchao_available = lambda: False; _lt.is_torchao_available = lambda: False
    except Exception as e: print("torchao patch skipped:", e, flush=True)
    rows = json.load(open(os.path.join(a.work, "gen.json")))
    gold_map = {r["idx"]: r["gold"] for r in rows}
    df = load_gsm8k("train"); qmap = {r["idx"]: df.question[r["idx"]] for r in rows}
    if a.holdout: rows = rows[:-a.holdout]   # m3-dpo-ckpt: last `holdout` q (gen order) = label-free monitor, never in pairs
    if a.q_lim: rows = rows[:a.q_lim]   # m3-dpo-data: first q_lim train q in gen order (shuffle seed 2029)
    if a.cap_like:   # m3-dpo-reg: use all rows but cap pairs at the count the first cap_like q would give (steps-matched)
        _, st0 = build_pairs(rows[:a.cap_like], a.cap, a.train_seed); a.cap = st0["E"]; print("cap_like ->", a.cap, flush=True)
    sets, stats = build_pairs(rows, a.cap, a.train_seed)
    stats["n_q"] = len(rows)
    json.dump(stats, open(os.path.join(a.out, f"train_stats_{a.name}.json"), "w"), indent=1)
    print("train stats", json.dumps(stats), flush=True)
    cuda = torch.cuda.is_available(); dev = "cuda" if cuda else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    def enc(i, t, sys_=SYS_COT):
        msgs = [{"role": "system", "content": sys_}, {"role": "user", "content": qmap[i]}]
        pr = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": t}], tokenize=False)
        pi, fi = tok(pr)["input_ids"], tok(full)["input_ids"][:a.max_len]
        return fi, [-100] * len(pi) + fi[len(pi):]
    # m3-soup-anchor: anchor set = train q where all 8 CoT answers agree and >=3 of 5 PAL agree with them (label-free);
    # target = the policy's own greedy CoT text. Used only by --variant ANCH (lam * per-token NLL, mb items per micro-step).
    anc = []
    for r in rows:
        c0 = r["cot"][0]
        if c0 is None: continue
        if ANC_PAL > 0 and (not all(same(x, c0) for x in r["cot"]) or sum(same(x, c0) for x in r["pal"]) < ANC_PAL): continue  # 0: smoke only
        anc.append((r["idx"], r["cot_texts"][0]))
    stats["anchor_items"] = len(anc); stats["anchor_correct"] = sum(same(extract(t), gold_map[i]) for i, t in anc) / max(1, len(anc))
    json.dump(stats, open(os.path.join(a.out, f"train_stats_{a.name}.json"), "w"), indent=1)
    print("anchor items", len(anc), "precision", round(stats["anchor_correct"], 4), flush=True)
    log = {}
    for arm in [a.variant if a.variant in ("LEN", "LM") else "MIXR"]:
        t0 = time.time(); torch.manual_seed(a.train_seed)
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16 if cuda else torch.float32).to(dev)
        model.gradient_checkpointing_enable(); model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        for p in model.parameters():
            if p.requires_grad: p.data = p.data.float()
        data = [(enc(i, c), enc(i, j)) for i, c, j in sets[arm]]
        if a.variant == "DUAL": data += [(enc(i, c, SYS_PAL), enc(i, j, SYS_PAL)) for i, c, j in sets["PAL"]]   # m3-dual
        adata = [enc(i, t) for i, t in anc] if a.variant == "ANCH" else []
        arng = random.Random(a.train_seed + 1); arng.shuffle(adata); apos = 0
        if not data: print(f"{arm}: no data, skipped", flush=True); continue
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
        mb, acc = a.mb, max(1, 16 // a.mb)
        total = math.ceil(len(data) * a.epochs / (mb * acc)); warm = max(1, total // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))
        scaler = torch.amp.GradScaler("cuda", enabled=cuda); step = 0; ckm = {}; rng = random.Random(a.train_seed); hist = []
        model.train()
        for ep in range(a.epochs):
            order = list(range(len(data))); rng.shuffle(order)
            for s in range(0, len(order), mb):
                if a.max_steps and step >= a.max_steps: break   # m3-iter-stop
                seqs = [data[j][0] for j in order[s:s + mb]] + [data[j][1] for j in order[s:s + mb]]
                n = len(seqs) // 2; L = max(len(x[0]) for x in seqs)
                ids = torch.tensor([x[0] + [tok.pad_token_id] * (L - len(x[0])) for x in seqs], device=dev)
                lab = torch.tensor([x[1] + [-100] * (L - len(x[1])) for x in seqs], device=dev)
                att = torch.tensor([[1] * len(x[0]) + [0] * (L - len(x[0])) for x in seqs], device=dev)
                if a.loss == "sampo":
                    with torch.no_grad(), model.disable_adapter(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                        ref_t, _ = seq_tok(model, ids, att, lab)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                        pol_t, tm = seq_tok(model, ids, att, lab)
                    rt = pol_t - ref_t; nt = tm.sum(-1)
                    margin = a.beta * torch.stack([sampo_sum(rt[i], tm[i], min(nt[i], nt[n + i])) - sampo_sum(rt[n + i], tm[n + i], min(nt[i], nt[n + i]))
                                                   for i in range(n)])
                    pol, ntok = pol_t.sum(-1), nt
                else:
                    with torch.no_grad(), model.disable_adapter(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                        ref, _ = seq_logp(model, ids, att, lab)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                        pol, ntok = seq_logp(model, ids, att, lab)
                    margin = a.beta * ((pol[:n] - ref[:n]) - (pol[n:] - ref[n:]))
                dpo = -torch.nn.functional.logsigmoid(margin).mean()
                nll = -(pol[:n] / ntok[:n].clamp(min=1)).mean()
                loss = (dpo + a.alpha * nll) / acc
                if adata:
                    aseq = [adata[(apos + k) % len(adata)] for k in range(mb)]; apos += mb
                    La = max(len(x[0]) for x in aseq)
                    aids = torch.tensor([x[0] + [tok.pad_token_id] * (La - len(x[0])) for x in aseq], device=dev)
                    alab = torch.tensor([x[1] + [-100] * (La - len(x[1])) for x in aseq], device=dev)
                    aatt = torch.tensor([[1] * len(x[0]) + [0] * (La - len(x[0])) for x in aseq], device=dev)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                        apol, antok = seq_logp(model, aids, aatt, alab)
                    loss = loss + a.lam * (-(apol / antok.clamp(min=1)).mean()) / acc
                scaler.scale(loss).backward()
                hist.append((dpo.item(), nll.item(), (margin > 0).float().mean().item(), margin.mean().item() / a.beta))
                if (s // mb + 1) % acc == 0 or s + mb >= len(order):
                    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
                    scaler.step(opt); scaler.update(); opt.zero_grad(); sched.step(); step += 1
                    if a.ckpt_every and step % a.ckpt_every == 0 and step < total:   # m3-dpo-ckpt
                        model.save_pretrained(os.path.join(a.work, f"lora_{a.name}_s{step}"))
                        h = hist[-10 * acc:]; ckm[step] = round(sum(x[3] for x in h) / len(h), 3)
                        print(f"ckpt {a.name}_s{step} margin {ckm[step]}", flush=True)
                    if step % 10 == 0:
                        h = hist[-10 * acc:]; m4 = [sum(x[k] for x in h) / len(h) for k in range(4)]
                        print(f"{arm} step {step}/{total} dpo {m4[0]:.4f} nll {m4[1]:.4f} acc {m4[2]:.3f} logratio_margin {m4[3]:.3f}", flush=True)
        model.save_pretrained(os.path.join(a.work, f"lora_{a.name}"))
        h0, h1 = hist[:40], hist[-40:]
        log[a.name] = dict(variant=a.variant, loss=a.loss, train_seed=a.train_seed, n_anchor=len(adata), n=len(data), steps=step, secs=round(time.time() - t0),
                        first=[round(sum(x[k] for x in h0) / len(h0), 4) for k in range(4)],
                        last=[round(sum(x[k] for x in h1) / len(h1), 4) for k in range(4)], total=total, ckpt_margin=ckm)
        print(f"trained {a.name}: {json.dumps(log[a.name])} (dpo, nll, pair-acc, logratio margin)", flush=True)
        del model, opt; cuda and torch.cuda.empty_cache()
    json.dump(log, open(os.path.join(a.out, f"train_log_{a.name}.json"), "w"), indent=1)

def paired(rx, ry):
    if not rx: return None  # #29: empty BBH list on the test split crashed run 1 (ZeroDivisionError)
    f = sum(p and not q for p, q in zip(rx, ry)); b = sum(q and not p for p, q in zip(rx, ry))
    return dict(diff=round(100 * (sum(rx) - sum(ry)) / len(rx), 2), fixed=f, broken=b, p=round(sign_p(f, b), 4))

def eval_items(a):  # session #24: --split test = full GSM8K test set (review 2026-11-15: train items look contaminated)
    if a.split == "test":
        df = load_gsm8k("test"); return df, list(range(len(df)))[:a.n_test]
    if a.split == "monitor":   # m3-dpo-ckpt: held-out train q from gen.json (last `holdout` rows; excluded from pairs)
        rows = json.load(open(os.path.join(a.work, "gen.json")))[-a.holdout:]
        return load_gsm8k("train"), [r["idx"] for r in rows]
    df = load_gsm8k("train")                                    # held-out GSM8K-train questions: never used in gen/train
    idx = list(range(len(df))); random.Random(2029).shuffle(idx); return df, idx[4500:4500 + a.n_test]

def phase_eval(a):
    df, idx = eval_items(a)
    golds = [gold_of(df.answer[i]) for i in idx]
    votes = [None] * len(idx)
    if a.split == "monitor":
        vm = {r["idx"]: label_of("MIXR", r) for r in json.load(open(os.path.join(a.work, "gen.json")))}; votes = [vm[i] for i in idx]
    arms = [x for x in a.eval_arms.split(",") if x == "BASE" or os.path.exists(os.path.join(a.work, f"lora_{x}"))]
    g = Gen(a, lora_paths=True); prompts = [g.chat(SYS_PAL if a.fmt == "pal" else SYS_COT, df.question[i]) for i in idx]
    for j, arm in enumerate(arms):
        t0 = time.time()
        g.set_lora(None if arm == "BASE" else os.path.join(a.work, f"lora_{arm}"))
        outs, ntok = g(prompts, 1, 0.0, lora_id=j + 1 + 10 * a.eval_round)
        if a.fmt == "pal":   # m3-dual: greedy PAL program, executed
            with ThreadPoolExecutor(8) as ex: preds = list(ex.map(run_code, [o[0] for o in outs]))
        else: preds = [extract(o[0]) for o in outs]
        res = [same(p, gg) for p, gg in zip(preds, golds)]
        with open(os.path.join(a.out, f"{a.tag}eval_{arm}.jsonl"), "w") as f:
            for i, p, o, c, v in zip(idx, preds, outs, res, votes):
                f.write(json.dumps(dict(idx=i, pred=p, correct=c, vote=v, vote_correct=None if v is None else same(p, v), ntok=len(g.tok(o[0])["input_ids"]), tail=o[0][-300:])) + "\n")
        print(f"eval {arm}: gsm8k={sum(res)/len(idx):.4f} tok/q={ntok/len(idx):.0f} {time.time()-t0:.0f}s", flush=True)
        if a.backend == "hf" and arm != "BASE":
            del g; g = Gen(a, lora_paths=True)

def phase_soup(a):
    """Exact average of the seeds' LoRA deltas as one rank-64 LoRA: A=[A1;A2;A3;0], B=[B1 B2 B3 0]/k, same scaling (alpha/r=2)."""
    import torch
    from safetensors.torch import load_file, save_file
    names = a.soup.split(","); k = len(names); sds = []
    for nm in names:
        d = os.path.join(a.work, f"lora_{nm}"); sds.append(load_file(os.path.join(d, "adapter_model.safetensors")))
        cfg = json.load(open(os.path.join(d, "adapter_config.json")))
    r0 = cfg["r"]; R = 64; assert r0 * k <= R and cfg["lora_alpha"] / r0 == 2.0
    out = {}
    for key_ in sds[0]:
        if "lora_A" in key_:
            A = torch.cat([sd[key_].float() for sd in sds], 0)
            out[key_] = torch.cat([A, torch.zeros(R - A.shape[0], A.shape[1])], 0).contiguous()
        elif "lora_B" in key_:
            B = torch.cat([sd[key_].float() / k for sd in sds], 1)
            out[key_] = torch.cat([B, torch.zeros(B.shape[0], R - B.shape[1])], 1).contiguous()
        else: raise ValueError(key_)
    d = os.path.join(a.work, f"lora_{a.soup_name}"); os.makedirs(d, exist_ok=True)
    save_file(out, os.path.join(d, "adapter_model.safetensors"))
    cfg["r"] = R; cfg["lora_alpha"] = 2 * R
    json.dump(cfg, open(os.path.join(d, "adapter_config.json"), "w"), indent=1)
    # check exactness on one module: delta(SOUP) == mean(delta_i)
    kA = next(x for x in out if "lora_A" in x); kB = kA.replace("lora_A", "lora_B")
    ds = out[kB] @ out[kA]; dm = sum(sd[kB].float() @ sd[kA].float() for sd in sds) / k
    print(f"soup of {names}: {len(out)} tensors, max |delta diff| = {float((ds - dm).abs().max()):.2e}", flush=True)

def phase_merge(a):  # m3-iter-stop (from m3-dpo-iter): fold a LoRA into the weights (fp32 on CPU), save fp16 + tokenizer
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    try:
        import peft.import_utils as _iu, peft.tuners.lora.torchao as _lt
        _iu.is_torchao_available = lambda: False; _lt.is_torchao_available = lambda: False
    except Exception as e: print("torchao patch skipped:", e, flush=True)
    m = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32)
    m = PeftModel.from_pretrained(m, a.merge_lora).merge_and_unload()
    m.half().save_pretrained(a.merged, safe_serialization=True)
    AutoTokenizer.from_pretrained(a.model).save_pretrained(a.merged)
    print("merged", a.merge_lora, "->", a.merged, os.listdir(a.merged), flush=True)

def vote(c):  # identical to gsm8k-g3confirm/analyze.py: plurality, ties to the earliest (greedy CoT first)
    s = {}
    for v in c:
        if v is None: continue
        k = round(v, 4); s[k] = s.get(k, 0) + 1
    return max(s, key=lambda k: s[k]) if s else None

def phase_g3(a):
    df, idx = eval_items(a)
    golds = [gold_of(df.answer[i]) for i in idx]
    arms = ["BASE"] + [x for x in ARMS if os.path.exists(os.path.join(a.work, f"lora_{x}"))]
    g = Gen(a, lora_paths=True); pp = [g.chat(SYS_PAL, df.question[i]) for i in idx]
    summ = {}
    for j, arm in enumerate(arms):
        t0 = time.time()
        greedy = {}
        for line in open(os.path.join(a.out, f"{a.tag}eval_{arm}.jsonl")):
            r = json.loads(line)
            if "idx" in r: greedy[r["idx"]] = r["pred"]
        g.set_lora(None if arm == "BASE" else os.path.join(a.work, f"lora_{arm}"))
        outs, ntok = g(pp, 3, 0.7, lora_id=j + 1)
        texts = [t for o in outs for t in o]
        with ThreadPoolExecutor(8) as ex: ans = list(ex.map(run_code, texts))
        ok = []
        with gzip.open(os.path.join(a.out, f"{a.tag}g3_{arm}.jsonl.gz"), "wt") as f:
            for k, (i, gd) in enumerate(zip(idx, golds)):
                pals = ans[3 * k:3 * k + 3]; v = vote([greedy[i]] + pals); ok.append(same(v, gd))
                f.write(json.dumps(dict(idx=i, gold=gd, greedy=greedy[i], pal=pals, g3=v, correct=ok[-1],
                                        pal_tails=[t[-250:] for t in outs[k]])) + "\n")
        summ[arm] = dict(g3_acc=round(sum(ok) / len(idx), 4), pal_tok_per_q=round(ntok / len(idx), 1),
                         pal_exec_rate=round(sum(x is not None for x in ans) / len(ans), 4),
                         pal1_acc=round(sum(same(ans[3 * k], gd) for k, gd in enumerate(golds)) / len(idx), 4))
        print(f"g3 {arm}: {json.dumps(summ[arm])} {time.time()-t0:.0f}s", flush=True)
        if a.backend == "hf" and arm != "BASE":
            del g; g = Gen(a, lora_paths=True)
    json.dump(summ, open(os.path.join(a.out, f"{a.tag}g3_summary.json"), "w"), indent=1)

def phase_mix(a):  # session #48: M5 stage -- mix7 vote (2 CoT T=.7 + 5 PAL T=.7; gsm8k-mixvote2 P1) per arm on test
    df, idx = eval_items(a)
    golds = [gold_of(df.answer[i]) for i in idx]
    arms = [x for x in a.mix_arms.split(",") if x == "BASE" or os.path.exists(os.path.join(a.work, f"lora_{x}"))]
    g = Gen(a, lora_paths=True)  # deciding arm (T3D) first, BASE last
    cp = [g.chat(SYS_COT, df.question[i]) for i in idx]; pp = [g.chat(SYS_PAL, df.question[i]) for i in idx]
    summ = {}
    for j, arm in enumerate(arms):
        t0 = time.time()
        try:
            greedy = {}
            for line in open(os.path.join(a.out, f"{a.tag}eval_{arm}.jsonl")):
                r = json.loads(line)
                if "idx" in r: greedy[r["idx"]] = r["pred"]
            g.set_lora(None if arm == "BASE" else os.path.join(a.work, f"lora_{arm}"))
            KC = int(os.environ.get("MIX_KC", "2"))
            couts, ctok = g(cp, KC, 0.7, lora_id=j + 1)
            KP = int(os.environ.get("MIX_KP", "5"))
            pouts, ptok = g(pp, KP, 0.7, lora_id=j + 1)
            ptexts = [t for o in pouts for t in o]
            with ThreadPoolExecutor(8) as ex: pans = list(ex.map(run_code, ptexts))
            ok, okg3, okc = [], [], []
            with gzip.open(os.path.join(a.out, f"{a.tag}mix_{arm}.jsonl.gz"), "wt") as f:
                for k, (i, gd) in enumerate(zip(idx, golds)):
                    cots = [extract(t) for t in couts[k]]; pals = pans[KP * k:KP * k + KP]
                    v = vote(cots[:2] + pals[:5]); ok.append(same(v, gd)); okg3.append(same(vote([greedy.get(i)] + pals[:3]), gd))
                    vc = vote(cots + pals[:3]); okc.append(same(vc, gd))
                    f.write(json.dumps(dict(idx=i, gold=gd, greedy=greedy.get(i), cot=cots, pal=pals, mix7=v, correct=ok[-1], mix7c=vc, correct_c=okc[-1],
                                            cot_tails=[t[-200:] for t in couts[k]], pal_tails=[t[-120:] for t in pouts[k]], cot_ntok=[len(g.tok(t)['input_ids']) for t in couts[k]], pal_ntok=[len(g.tok(t)['input_ids']) for t in pouts[k]])) + "\n")
            summ[arm] = dict(mix7_acc=round(sum(ok) / len(idx), 4), g3_acc=round(sum(okg3) / len(idx), 4),
                             mix7c_acc=round(sum(okc) / len(idx), 4), k_cot=KC,
                             k_pal=KP, mix7_tok_per_q=round((ctok * 2 / KC + ptok * 5 / KP) / len(idx), 1),
                             mix7c_tok_per_q=round((ctok * min(KC, 4) / KC + ptok * 3 / KP) / len(idx), 1), cot_tok_per_q=round(ctok / len(idx), 1),
                             pal_tok_per_q=round(ptok / len(idx), 1), pal_exec_rate=round(sum(x is not None for x in pans) / max(1, len(pans)), 4))
            print(f"mix {arm}: {json.dumps(summ[arm])} {time.time()-t0:.0f}s", flush=True)
        except Exception:
            import traceback; traceback.print_exc()
        json.dump(summ, open(os.path.join(a.out, f"{a.tag}mix_summary.json"), "w"), indent=1)
        if a.backend == "hf" and arm != "BASE":
            del g; g = Gen(a, lora_paths=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all"); ap.add_argument("--backend", default="auto")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--n_train", type=int, default=None); ap.add_argument("--n_test", type=int, default=1500)
    ap.add_argument("--n_bbh", type=int, default=250); ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--k_cot", type=int, default=7); ap.add_argument("--k_pal", type=int, default=4); ap.add_argument("--max_new", type=int, default=512)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--seed", type=int, default=4041)
    ap.add_argument("--cap", type=int, default=2000); ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--mb", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=768); ap.add_argument("--arms", default="MIXR")
    ap.add_argument("--train_seed", type=int, default=2029); ap.add_argument("--split", default="train"); ap.add_argument("--tag", default="")
    ap.add_argument("--variant", default="MIXR"); ap.add_argument("--name", default="M1"); ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--eval_arms", default="BASE"); ap.add_argument("--eval_round", type=int, default=0); ap.add_argument("--soup", default="M1,M2,M3"); ap.add_argument("--soup_name", default="SOUP")
    ap.add_argument("--q_lim", type=int, default=0); ap.add_argument("--loss", default="dpo"); ap.add_argument("--cap_like", type=int, default=0); ap.add_argument("--mix_arms", default="BASE")
    ap.add_argument("--holdout", type=int, default=0); ap.add_argument("--ckpt_every", type=int, default=0)
    ap.add_argument("--fmt", default="cot"); ap.add_argument("--q_off", type=int, default=0); ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--merge_lora", default=""); ap.add_argument("--merged", default="/tmp/r1m")
    ap.add_argument("--work", default="/tmp/m3stack"); ap.add_argument("--out", default=HERE)
    a = ap.parse_args(); os.makedirs(a.work, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    if a.phase != "all":
        # #29: run 1's crashed phase never exited (vLLM shutdown hang) and burned 190 GPU min; hard-exit either way.
        rc = 0
        try:
            {"gen": phase_gen, "train": phase_train, "eval": phase_eval, "g3": phase_g3, "soup": phase_soup, "mix": phase_mix, "merge": phase_merge}[a.phase](a)
        except BaseException:
            import traceback; traceback.print_exc(); rc = 1
        import gc; gc.collect(); sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)
    T0 = time.time(); LIMIT = float(os.environ.get("JOB_MIN", "215")) * 60
    if a.backend == "auto":
        a.backend = "hf"
        try:
            try: import vllm, peft  # Modal image has them; Kaggle needs pip
            except ImportError: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "peft"], timeout=1200, check=True)
            subprocess.run([sys.executable, "-c", "from vllm import LLM, SamplingParams; "
                            f"l=LLM('{a.model}', dtype='half', max_model_len=1024, gpu_memory_utilization=0.5); "
                            "print('VLLM_OK', l.generate(['2+2='], SamplingParams(max_tokens=8))[0].outputs[0].text)"],
                           timeout=900, check=True)
            a.backend = "vllm"
        except Exception as e:
            print("vLLM unavailable, falling back to HF:", repr(e)[:300], flush=True)
    if a.n_train is None: a.n_train = 7473 if a.backend == "vllm" else 1200
    print(f"backend={a.backend} n_train={a.n_train}", flush=True)
    argv, skip = [], False
    for x in sys.argv[1:]:
        if skip: skip = False; continue
        if x in ("--backend", "--n_train"): skip = True; continue
        argv.append(x)
    base = [sys.executable, os.path.abspath(__file__)] + argv
    common = ["--backend", a.backend, "--n_train", str(a.n_train)]
    # m5-stop driver: two stopped CoT-only MIXR seeds on one fresh gen sample, exact soup of the picks; test greedy + mix7/mix7c.
    SEED = dict(g=4081, ts1=7331, ts2=7332, mix=4091)
    print("seeds", SEED, flush=True)
    os.environ.setdefault("MIX_KC", "4"); os.environ.setdefault("MIX_KP", "8")

    def flow(sm):
        n = 16 if sm else a.n_train; ho = 4 if sm else 500
        w = a.work + ("_smoke" if sm else ""); out = (a.work + "_smoke_out") if sm else a.out
        os.makedirs(out, exist_ok=True)
        env = dict(os.environ, MIXR_MINV="1", ANCHOR_MIN_PAL="0") if sm else None
        ck, mx = (1, 2) if sm else (20, 160)
        C0 = ["--backend", a.backend, "--n_train", str(n), "--out", out, "--holdout", str(ho), "--work", w] + (["--n_test", "4", "--cap", "40", "--epochs", "6", "--max_len", "200"] if sm else ["--cap", "4370"])
        def run(ph, ex, est=0):
            el = (time.time() - T0) / 60
            if est and el + est > LIMIT / 60:
                print(f"SKIP {ph} {ex[:6]}: {el:.0f} min + est {est} > {LIMIT/60:.0f}", flush=True); return 1
            t0 = time.time(); rc = 1
            for att in range(2):   # one retry (transient hub/network errors)
                try: rc = subprocess.run(base + ["--phase", ph] + C0 + ex, env=env, timeout=1200 if sm else max(600, LIMIT - (time.time() - T0))).returncode
                except subprocess.TimeoutExpired: rc = -9
                print(f"{'SMOKE ' if sm else ''}PHASE {ph} {' '.join(ex)[:150]} attempt {att} rc={rc} {time.time()-t0:.0f}s (total {(time.time()-T0)/60:.0f} min)", flush=True)
                if rc == 0 or rc == -9: break
                time.sleep(20)
            return rc
        def cands(nm):
            st = sorted(int(d.split("_s")[1]) for d in os.listdir(w) if d.startswith(f"lora_{nm}_s"))
            return [f"{nm}_s{k}" for k in st] + ([nm] if os.path.exists(os.path.join(w, f"lora_{nm}")) else [])
        def agree(tag, arm):
            p = os.path.join(out, f"{tag}eval_{arm}.jsonl")
            if not os.path.exists(p): return None
            rs = [r for r in map(json.loads, open(p)) if r["vote"] is not None]
            return sum(r["vote_correct"] for r in rs) / max(1, len(rs))
        def pick(name, tags, arms):   # Rule A; ties -> earlier
            best, sc = None, {}
            for arm in arms:
                v = [agree(t, arm) for t in tags]
                if any(x is None for x in v): continue
                sc[arm] = sum(v) / len(v)
                if best is None or sc[arm] > sc[best]: best = arm
            print(f"PICK {name}: {best} {json.dumps({k: round(v, 4) for k, v in sc.items()})}", flush=True)
            pk = os.path.join(out, "picks.json"); d = json.load(open(pk)) if os.path.exists(pk) else {}
            d[name] = dict(pick=best, tags=tags, scores=sc); json.dump(d, open(pk, "w"), indent=1)
            return best
        M = lambda tag, r: ["--split", "monitor", "--tag", tag, "--n_test", str(ho), "--eval_round", str(r), "--fmt", "cot"]
        TR = lambda nm, ts: ["--variant", "MIXR", "--name", nm, "--train_seed", str(ts), "--ckpt_every", str(ck), "--max_steps", str(mx)]
        if run("gen", ["--seed", str(SEED["g"])]) != 0: return 1
        picks = []
        for r, (nm, ts) in enumerate([("S1", SEED["ts1"]), ("S2", SEED["ts2"])]):
            if run("train", TR(nm, ts), 25) != 0: continue
            Cs = cands(nm); run("eval", M(f"mon{nm}_", 2 * r) + ["--eval_arms", ",".join(["BASE"] + Cs)])
            p = pick(nm, [f"mon{nm}_"], ["BASE"] + Cs)
            if sm and p == "BASE" and Cs: p = Cs[-1]   # smoke: exercise soup/mix on trained arms even if BASE wins
            if p and p != "BASE": picks.append(p)
        arms = list(picks)
        if len(picks) == 2 and run("soup", ["--soup", ",".join(picks), "--soup_name", "SOUP"]) == 0: arms.append("SOUP")
        arms.append("BASE")
        run("eval", ["--split", "test", "--tag", "test_", "--eval_round", "6", "--fmt", "cot", "--eval_arms", ",".join(arms)])
        marms = list(picks) + ["BASE"] + (["SOUP"] if "SOUP" in arms else [])   # #60: BASE before SOUP (P2 needs BASE; SOUP least decisive)
        run("mix", ["--split", "test", "--tag", "test_", "--seed", str(SEED["mix"]), "--mix_arms", ",".join(marms)])
        return 0

    if flow(True) != 0: print("smoke failed; stopping before the full run"); sys.exit(1)
    if os.environ.get("SMOKE_ONLY"): print("SMOKE_ONLY done"); sys.stdout.flush(); os._exit(0)
    flow(False)
    print("DONE")
    sys.stdout.flush(); os._exit(0)

if __name__ == "__main__":
    main()
