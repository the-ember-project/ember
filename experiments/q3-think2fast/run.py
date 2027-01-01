"""q3-think2fast (#117): label-free think->non-think self-distillation on Qwen3-1.7B, BBH 22 tasks. See README.
Phases run as subprocesses in their own process groups (killpg after; vLLM EngineCore orphans, rg-recipe #102).
FAKE=1: CPU logic test (HF backend, Qwen3-0.6B, tiny budgets, TASKS_OVERRIDE)."""
import argparse, gzip, json, math, os, random, signal, subprocess, sys, time
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import bbhlib as B
FAKE = bool(os.environ.get("FAKE"))

def post(x): return x.split("</think>")[-1].lstrip()

# ---------------- generation ----------------
class Gen:
    def __init__(self, a, lora=False, think=False):
        self.a, self.think = a, think
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
        self.lora = None
        if a.backend == "vllm":
            from vllm import LLM
            kw = dict(enable_lora=True, max_lora_rank=16, max_loras=1) if lora else {}
            self.llm = LLM(a.model, dtype="bfloat16", gpu_memory_utilization=0.88,
                           max_model_len=(a.think_max + 800) if think else 2048, seed=a.seed, **kw)
        else:
            import torch
            from transformers import AutoModelForCausalLM
            self.base = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32); self.model = self.base

    def set_lora(self, path):
        self.lora = path
        if self.a.backend != "vllm":
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM
            self.base = AutoModelForCausalLM.from_pretrained(self.a.model, torch_dtype=torch.float32)
            self.model = PeftModel.from_pretrained(self.base, path) if path else self.base

    def chat(self, q, t):
        return self.tok.apply_chat_template([{"role": "user", "content": q + "\n\n" + B.cot_instr(t)}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=self.think)

    def __call__(self, prompts, n, mode, max_new, seed, lora_id=0):
        """mode: think (T.6), sample (T.7 non-think), greedy."""
        a = self.a
        if a.backend == "vllm":
            from vllm import SamplingParams
            kw = {}
            if self.lora:
                from vllm.lora.request import LoRARequest
                kw["lora_request"] = LoRARequest(f"a{lora_id}", lora_id, self.lora)
            sp = {"think": dict(temperature=0.6, top_p=0.95, top_k=20), "sample": dict(temperature=0.7, top_p=0.8, top_k=20),
                  "greedy": dict(temperature=0.0)}[mode]
            outs = self.llm.generate(prompts, SamplingParams(n=n, max_tokens=max_new, seed=seed, **sp), **kw)
            return [[c.text for c in o.outputs] for o in outs], [[len(c.token_ids) for c in o.outputs] for o in outs]
        import torch
        torch.manual_seed(seed); res, nt = [], []
        for p in prompts:
            enc = self.tok([p], return_tensors="pt", add_special_tokens=False)
            kw = dict(do_sample=True, temperature=0.7, top_p=0.8) if mode != "greedy" else dict(do_sample=False)
            with torch.no_grad():
                o = self.model.generate(**enc, max_new_tokens=max_new, num_return_sequences=n, pad_token_id=self.tok.eos_token_id, **kw)
            o = o[:, enc["input_ids"].shape[1]:]
            res.append(self.tok.batch_decode(o, skip_special_tokens=True)); nt.append([int((r != self.tok.eos_token_id).sum()) for r in o])
        return res, nt

def pool(a):
    items = B.load_items(125); per = {}
    for it in items:
        if it[2] == "train": per.setdefault(it[1], []).append(it)
    return [it for t in per for it in per[t][:a.n_pool]]

def phase_gen(a):
    items = pool(a); mode = a.gen_mode; think = mode == "think"
    g = Gen(a, think=think); t0 = time.time()
    path = os.path.join(a.work, f"gen_{mode}.jsonl")
    if os.path.exists(path): os.remove(path)
    k, mx = (a.k_think, a.think_max) if think else (a.k_fast, a.fast_max)
    nun = nall = ncap = 0; CH = 330
    for s in range(0, len(items), CH):   # appended per chunk
        ch = items[s:s + CH]
        texts, nt = g([g.chat(q, t) for _, t, _, q, _ in ch], k, "think" if think else "sample", mx, a.seed)
        with open(path, "a") as f:
            for (uid, t, sp, q, gold), tx, n in zip(ch, texts, nt):
                ans = [(B.parse_ans(post(x), t, q) if ("</think>" in x or m < mx) else None) if think else
                       (B.parse_ans(x, t, q) if m < mx else None) for x, m in zip(tx, n)]
                nun += sum(x is None for x in ans); nall += len(ans); ncap += sum(m >= mx for m in n)
                f.write(json.dumps(dict(uid=uid, task=t, q=q, gold=gold, ans=ans, ntok=n,
                                        texts=[post(x) for x in tx] if think else tx)) + "\n")
        print(f"gen {mode} chunk {s} {time.time()-t0:.0f}s unparsed {nun}/{nall} cap {ncap}", flush=True)
    with open(path) as f, gzip.open(os.path.join(a.out, f"gen_{mode}.jsonl.gz"), "wt") as g2:
        for line in f:
            r = json.loads(line)
            g2.write(json.dumps(dict({k2: r[k2] for k2 in ("uid", "task", "gold", "ans", "ntok")},
                                     tails=[x[-100:] for x in r["texts"]])) + "\n")
    print(f"gen {mode} done {len(items)} items {time.time()-t0:.0f}s unparsed {nun}/{nall} cap {ncap}", flush=True)

# ---------------- training data ----------------
def labels(a):
    th = {json.loads(l)["uid"]: json.loads(l) for l in open(os.path.join(a.work, "gen_think.jsonl"))}
    fa = {json.loads(l)["uid"]: json.loads(l) for l in open(os.path.join(a.work, "gen_sample.jsonl"))}
    lab = {}
    for u, r in fa.items():
        c = Counter(x for x in r["ans"] if x is not None)
        own = c.most_common(1)[0][0] if c and c.most_common(1)[0][1] >= (1 if a.smoke else 3) else None
        t = th.get(u); tl = None
        if t and all(x is not None for x in t["ans"]) and len(set(t["ans"])) == 1: tl = t["ans"][0]
        if a.smoke and tl is None: tl = next((x for x in r["ans"] if x is not None), None)   # smoke only: exercise training
        lab[u] = dict(own=own, thk=tl)
    return th, fa, lab

def build(a, arm):
    th, fa, lab = labels(a); rng = random.Random(2117); st = Counter()
    for u in fa:
        L = lab[u]; g = fa[u]["gold"]
        for s in ("own", "thk"):
            if L[s] is not None: st[f"{s}_labelled"] += 1; st[f"{s}_correct"] += L[s] == g
        st["items"] += 1; st["base_sample_acc"] += sum(x == g for x in fa[u]["ans"]) / len(fa[u]["ans"])
    st["base_sample_acc"] = round(st["base_sample_acc"] / max(1, st["items"]), 4)
    if arm == "S2D":
        ex = []
        for u, L in lab.items():
            t = th.get(u)
            if L["thk"] is None or t is None: continue
            c = [x for x, y in zip(t["texts"], t["ans"]) if y == L["thk"] and len(x) >= 100]
            if a.smoke and not c: c = [x for x in fa[u]["texts"] if x]   # smoke only
            if not c: continue
            ex.append(dict(uid=u, q=fa[u]["q"], task=fa[u]["task"], y=min(c, key=len), lab_correct=L["thk"] == fa[u]["gold"]))
        rng.shuffle(ex)
        st = dict(st, examples=len(ex), lab_precision=round(sum(e["lab_correct"] for e in ex) / max(1, len(ex)), 4),
                  mean_chars=round(sum(len(e["y"]) for e in ex) / max(1, len(ex))))
        return ex, st
    P = {}
    for s in ("own", "thk"):
        P[s] = []
        for u, L in lab.items():
            if L[s] is None: continue
            r = fa[u]; ok = [(x, n) for x, y, n in zip(r["texts"], r["ans"], r["ntok"]) if y == L[s] and n < a.fast_max]
            bad = [(x, n) for x, y, n in zip(r["texts"], r["ans"], r["ntok"]) if y is not None and y != L[s] and n < a.fast_max]
            if a.smoke and not bad: bad = [(x, n) for x, n in zip(r["texts"], r["ntok"]) if ok and x != ok[0][0]][:1]
            for (c, nc), (rj, nr) in list(zip(ok, bad))[:2]:
                P[s].append(dict(uid=u, q=r["q"], task=r["task"], chosen=c, rejected=rj, nc=nc, nr=nr,
                                 lab_correct=L[s] == r["gold"], chosen_correct=L[s] == r["gold"]))
    n = min(len(P["own"]), len(P["thk"]))
    raw = {s: len(P[s]) for s in P}
    ex = P[arm.lower()][:]; rng.shuffle(ex); ex = ex[:n]
    st = dict(st, raw_pairs=raw, examples=len(ex), lab_precision=round(sum(e["lab_correct"] for e in ex) / max(1, len(ex)), 4),
              chosen_tok=round(sum(e["nc"] for e in ex) / max(1, len(ex))), rejected_tok=round(sum(e["nr"] for e in ex) / max(1, len(ex))),
              tasks=dict(Counter(e["task"][:20] for e in ex)))
    return ex, st

def phase_train(a):
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    try:
        import peft.import_utils as _iu, peft.tuners.lora.torchao as _lt
        _iu.is_torchao_available = lambda: False; _lt.is_torchao_available = lambda: False
    except Exception as e: print("torchao patch skipped:", e, flush=True)
    ex, st = build(a, a.arm)
    print("examples", a.name, json.dumps(st), flush=True)
    json.dump(st, open(os.path.join(a.out, f"examples_{a.name}.json"), "w"), indent=1)
    if not ex: raise RuntimeError("no training examples")
    cuda = torch.cuda.is_available(); dev = "cuda" if cuda else "cpu"; adt = torch.bfloat16
    tok = AutoTokenizer.from_pretrained(a.model); END = tok.convert_tokens_to_ids("<|im_end|>")
    def pids(q, t):
        s = tok.apply_chat_template([{"role": "user", "content": q + "\n\n" + B.cot_instr(t)}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False)
        return tok(s, add_special_tokens=False)["input_ids"]
    def yids(x): return tok(x, add_special_tokens=False)["input_ids"][:a.max_y] + [END]
    data = [(pids(e["q"], e["task"]), yids(e["y"]), None) if a.arm == "S2D" else
            (pids(e["q"], e["task"]), yids(e["chosen"]), yids(e["rejected"])) for e in ex]
    torch.manual_seed(a.train_seed); t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=(adt if cuda else torch.float32)).to(dev)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for p in model.parameters():
        if p.requires_grad: p.data = p.data.float()
    def ylogp(p, y):
        ids = torch.tensor([p + y], device=dev); K = len(y) + 1
        with torch.autocast("cuda", dtype=adt, enabled=cuda):
            try: lg = model(input_ids=ids, logits_to_keep=K).logits
            except TypeError: lg = model(input_ids=ids).logits
        lg = lg[0, -K:][:-1].float()
        return torch.gather(lg.log_softmax(-1), 1, torch.tensor(y, device=dev)[:, None]).squeeze(1)
    params = [p for p in model.parameters() if p.requires_grad]
    lr = a.lr_sft if a.arm == "S2D" else a.lr
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    acc = 16; total = math.ceil(len(data) / acc); warm = max(1, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))
    step = 0; rng = random.Random(a.train_seed); hist = []
    model.train(); order = list(range(len(data))); rng.shuffle(order)
    for s, j in enumerate(order):
        sp, yc, yr = data[j]
        if yr is None:
            lc = ylogp(sp, yc); loss = -lc.mean(); hist.append((loss.item(), loss.item(), 0.0, 0.0))
        else:
            with torch.no_grad(), model.disable_adapter():
                rc, rr = ylogp(sp, yc).sum(), ylogp(sp, yr).sum()
            lc = ylogp(sp, yc); pc = lc.sum(); pr = ylogp(sp, yr).sum()
            margin = a.beta * ((pc - rc) - (pr - rr))
            dpo = -torch.nn.functional.logsigmoid(margin); nll = -lc.mean()
            loss = dpo + a.alpha * nll
            hist.append((dpo.item(), nll.item(), float(margin.item() > 0), margin.item() / a.beta))
        if not math.isfinite(hist[-1][0]): raise RuntimeError(f"non-finite loss at example {s}")
        (loss / acc).backward()
        if (s + 1) % acc == 0 or s + 1 == len(order):
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(); sched.step(); step += 1
            if step % 10 == 0 or a.smoke:
                h = hist[-10 * acc:]; m4 = [sum(x[k] for x in h) / len(h) for k in range(4)]
                print(f"{a.name} step {step}/{total} loss {m4[0]:.4f} nll {m4[1]:.4f} acc {m4[2]:.3f} margin {m4[3]:.3f} {time.time()-t0:.0f}s", flush=True)
    model.save_pretrained(os.path.join(a.work, f"lora_{a.name}"))
    h0, h1 = hist[:40], hist[-40:]
    log = dict(arm=a.arm, name=a.name, train_seed=a.train_seed, examples=len(data), steps=step, secs=round(time.time() - t0), lr=lr,
               first40=[round(sum(x[k] for x in h0) / len(h0), 4) for k in range(4)],
               last40=[round(sum(x[k] for x in h1) / len(h1), 4) for k in range(4)])
    json.dump(log, open(os.path.join(a.out, f"train_log_{a.name}.json"), "w"), indent=1)
    print(f"trained {a.name}: {json.dumps(log)} (loss, nll, pair-acc, logratio margin)", flush=True)

# ---------------- evaluation ----------------
def phase_eval(a):
    items = [it for it in B.load_items(a.n_eval) if it[2] == "held"]
    arms = [x for x in a.eval_arms.split(",") if x and (x == "BASE" or os.path.exists(os.path.join(a.work, f"lora_{x}")))]
    print("eval arms", arms, "items", len(items), flush=True)
    g = Gen(a, lora=True); prompts = [g.chat(q, t) for _, t, _, q, _ in items]
    for j, arm in enumerate(arms):
        t0 = time.time()
        g.set_lora(None if arm == "BASE" else os.path.join(a.work, f"lora_{arm}"))
        outs, nt = g(prompts, 1, "greedy", a.fast_max, a.seed, lora_id=j + 1)
        rows = [dict(uid=uid, task=t, gold=gold, ans=B.parse_ans(o[0], t, q), ntok=n[0], tail=o[0][-300:])
                for (uid, t, _, q, gold), o, n in zip(items, outs, nt)]
        with gzip.open(os.path.join(a.out, f"eval_{arm}.jsonl.gz"), "wt") as f:
            for r in rows: f.write(json.dumps(r) + "\n")
        accs = {}
        for r in rows: accs.setdefault(r["task"], []).append(r["ans"] == r["gold"])
        macro = sum(sum(v) / len(v) for v in accs.values()) / len(accs)
        print(f"eval {arm}: macro {macro:.4f} unparsed {sum(r['ans'] is None for r in rows)/len(rows):.3f} "
              f"cap {sum(r['ntok'] >= a.fast_max for r in rows)} tok/q {sum(r['ntok'] for r in rows)/len(rows):.0f} {time.time()-t0:.0f}s", flush=True)
        print("TAIL", arm, repr(rows[0]["tail"][-150:]), flush=True)

# ---------------- driver ----------------
def run_phase(argv, tmo):
    p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--one"] + argv, start_new_session=True)
    try: rc = p.wait(timeout=tmo)
    except subprocess.TimeoutExpired: rc = "timeout"
    try: os.killpg(p.pid, signal.SIGKILL)
    except Exception: pass
    return rc

def flow(a, sm, T0):
    w = a.work + ("_smoke" if sm else ""); out = (a.work + "_smoke_out") if sm else a.out
    os.makedirs(w, exist_ok=True); os.makedirs(out, exist_ok=True)
    C = ["--work", w, "--out", out, "--backend", a.backend, "--model", a.model]
    if sm: C += ["--n_pool", "2", "--n_eval", "2", "--smoke"] + (["--think_max", "48", "--fast_max", "48"] if FAKE else [])
    left = lambda: a.job_min * 60 - (time.time() - T0); rcs = []
    def ph(argv, cap, need_min=0, retry=False):
        if not sm and left() < need_min * 60: print("SKIP (time guard)", " ".join(argv), flush=True); return "skip"
        tmo = 1800 if sm else max(300, min(cap, left() - 90))
        rc = run_phase(C + argv, tmo)
        if retry and rc not in (0, "timeout"): rc = run_phase(C + argv, tmo)
        print("PHASE", " ".join(argv), "rc", rc, f"(total {(time.time()-T0)/60:.0f} min)", flush=True); rcs.append(rc); return rc
    if ph(["--phase", "gen", "--gen_mode", "think", "--seed", "11701"], 4500, retry=True) != 0: print("GEN FAILED", flush=True); return 1
    if ph(["--phase", "gen", "--gen_mode", "sample", "--seed", "11702"], 2400, retry=True) != 0: print("GEN FAILED", flush=True); return 1
    tr = lambda nm, arm, seed, need: ph(["--phase", "train", "--name", nm, "--arm", arm, "--train_seed", str(seed)], 2400, need, retry=True)
    ev = lambda arms, need: ph(["--phase", "eval", "--eval_arms", arms, "--seed", "11710"], 3600, need)
    tr("THK1", "THK", 11711, 0); tr("OWN1", "OWN", 11711, 0); tr("S2D1", "S2D", 11711, 0)
    ev("BASE,THK1,OWN1,S2D1", 0)
    tr("THK2", "THK", 11712, 60); tr("OWN2", "OWN", 11712, 45); tr("S2D2", "S2D", 11712, 30)
    ev("THK2,OWN2,S2D2", 10)
    return 1 if (sm and any(r != 0 for r in rcs)) else 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", action="store_true"); ap.add_argument("--phase"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--backend", default="hf" if FAKE else "vllm")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B" if FAKE else "Qwen/Qwen3-1.7B")
    ap.add_argument("--n_pool", type=int, default=60); ap.add_argument("--n_eval", type=int, default=125)
    ap.add_argument("--gen_mode", default="sample"); ap.add_argument("--k_think", type=int, default=2); ap.add_argument("--k_fast", type=int, default=4)
    ap.add_argument("--think_max", type=int, default=4096); ap.add_argument("--fast_max", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=11701); ap.add_argument("--max_y", type=int, default=1100)
    ap.add_argument("--arm", default="THK"); ap.add_argument("--name", default="X"); ap.add_argument("--train_seed", type=int, default=11711)
    ap.add_argument("--beta", type=float, default=0.1); ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--lr_sft", type=float, default=1e-4)
    ap.add_argument("--eval_arms", default="BASE"); ap.add_argument("--job_min", type=int, default=int(os.environ.get("JOB_MIN", "255")))
    ap.add_argument("--work", default="/tmp/t2f"); ap.add_argument("--out", default=os.path.join(HERE, "out"))
    a = ap.parse_args(); os.makedirs(a.work, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    if a.one:
        rc = 0
        try: {"gen": phase_gen, "train": phase_train, "eval": phase_eval}[a.phase](a)
        except BaseException:
            import traceback; traceback.print_exc(); rc = 1
        sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)
    T0 = time.time(); os.environ.setdefault("PYTHONHASHSEED", "0")
    if a.backend == "vllm":
        try: import vllm, peft  # noqa
        except ImportError: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "peft"], timeout=1500, check=False)
        os.system(f"{sys.executable} -m pip list 2>/dev/null | grep -iE '^(torch|vllm|transformers|peft) '")
    if flow(a, True, T0) != 0: print("SMOKE FAILED; stopping before the full run", flush=True); sys.stdout.flush(); os._exit(1)
    print(f"SMOKE OK ({(time.time()-T0)/60:.0f} min)", flush=True)
    if os.environ.get("SMOKE_ONLY"): sys.stdout.flush(); os._exit(0)
    flow(a, False, T0); print("DONE", flush=True); sys.stdout.flush(); os._exit(0)

if __name__ == "__main__":
    main()
