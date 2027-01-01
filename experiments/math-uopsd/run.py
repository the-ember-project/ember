"""math-uopsd (#115): label-free U-OPSD-style token-level self-distillation vs label-free DPO on the same disagreeing
rollouts, Qwen2.5-1.5B-Instruct, MATH numeric subset. See README. Driver: `python run.py` (Modal L4, one GPU; phases run
sequentially, each in its own process group with a timeout). CPU test: FAKE=1 python run.py (0.5B, HF backend, tiny)."""
import argparse, gzip, json, math, os, random, re, signal, subprocess, sys, time
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
FAKE = bool(os.environ.get("FAKE"))
SYS_COT = ("You are a careful math solver. Reason step by step, then give the final answer "
           "(a number: integer, decimal or fraction) in the form \\boxed{answer}.")
SUBJ = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"]

# ---------------- scorer (identical to m3-math-stack) ----------------
def boxed(s):
    i = s.rfind("\\boxed{")
    if i < 0: return None
    j = k = i + 7; d = 1
    while k < len(s) and d:
        d += (s[k] == "{") - (s[k] == "}"); k += 1
    return s[j:k - 1] if d == 0 else None

def num(b):
    try:
        v = _num(b)
        return v if v is None or math.isfinite(v) else None
    except (OverflowError, ValueError, ZeroDivisionError): return None

def _num(b):
    if b is None: return None
    b = b.strip()
    for t in ["\\!", "\\$", "$", ",", " ", "\\left", "\\right", "^\\circ", "^{\\circ}", "\\%", "%", "\\text{ }"]: b = b.replace(t, "")
    m = re.fullmatch(r"(-?)\\[dt]?frac\{?(-?\d+)\}?\{?(-?\d+)\}?", b)
    if m: return (-1 if m.group(1) else 1) * int(m.group(2)) / int(m.group(3)) if int(m.group(3)) else None
    m = re.fullmatch(r"\(?(-?\d+)\)?/\(?(\d+)\)?", b)
    if m: return int(m.group(1)) / int(m.group(2)) if int(m.group(2)) else None
    if re.fullmatch(r"-?\d*\.?\d+", b): return float(b)
    return None

def extract(text):
    try:
        v = num(boxed(text))
        if v is not None: return v
        m = re.findall(r"####\s*\$?(-?[\d,]*\.?\d+)", text)
        if m: s = m[-1]
        else:
            nums = re.findall(r"-?[\d,]*\.?\d+", text)
            if not nums: return None
            s = nums[-1]
        v = float(s.replace(",", ""))
        return v if math.isfinite(v) else None
    except Exception: return None

def same(a, b): return a is not None and b is not None and abs(a - b) <= 1e-4 * max(1.0, abs(b))
def key(v): return None if v is None else round(v, 4)
def sign_p(f, b):
    n = f + b
    if n == 0: return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(f, b) + 1)) / 2 ** n)

def load_math(split):
    from huggingface_hub import hf_hub_download
    import pandas as pd
    dfs = []
    for sj in SUBJ:
        d = pd.read_parquet(hf_hub_download("EleutherAI/hendrycks_math", f"{sj}/{split}-00000-of-00001.parquet", repo_type="dataset"))
        d["subject"] = sj; dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    df["gold"] = df.solution.map(lambda x: num(boxed(x)))
    return df[df.gold.notna()].reset_index(drop=True)

def sl(split, off, n):
    df = load_math(split); idx = list(range(len(df))); random.Random(2029).shuffle(idx)
    return df, idx[off:off + n]

def vote(ans):  # plurality over parsed answers; ties -> earliest
    c, first = Counter(), {}
    for i, x in enumerate(ans):
        if x is None: continue
        c[key(x)] += 1; first.setdefault(key(x), i)
    return max(c, key=lambda k: (c[k], -first[k])) if c else None

# ---------------- generation ----------------
class Gen:
    def __init__(self, a, lora=False):
        self.a = a
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
        if a.backend == "vllm":
            from vllm import LLM
            kw = dict(enable_lora=True, max_lora_rank=16, max_loras=1) if lora else {}
            self.llm = LLM(a.model, dtype="auto", gpu_memory_utilization=0.85, max_model_len=a.max_new + 1536, seed=a.seed, **kw)
        else:
            import torch
            from transformers import AutoModelForCausalLM
            self.base = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32); self.model = self.base
        self.lora = None

    def set_lora(self, path):
        self.lora = path
        if self.a.backend != "vllm":
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM
            self.base = AutoModelForCausalLM.from_pretrained(self.a.model, torch_dtype=torch.float32)   # fresh (peft injects in place)
            self.model = PeftModel.from_pretrained(self.base, path) if path else self.base

    def chat(self, q):
        return self.tok.apply_chat_template([{"role": "system", "content": SYS_COT}, {"role": "user", "content": q}],
                                            tokenize=False, add_generation_prompt=True)

    def __call__(self, prompts, n, temp, seed, lora_id=0):
        a = self.a
        if a.backend == "vllm":
            from vllm import SamplingParams
            kw = {}
            if self.lora:
                from vllm.lora.request import LoRARequest
                kw["lora_request"] = LoRARequest(f"a{lora_id}", lora_id, self.lora)
            outs = self.llm.generate(prompts, SamplingParams(n=n, temperature=temp, top_p=1.0, max_tokens=a.max_new, seed=seed), **kw)
            return [[c.text for c in o.outputs] for o in outs], [[len(c.token_ids) for c in o.outputs] for o in outs]
        import torch
        torch.manual_seed(seed); res, nt = [], []
        for p in prompts:
            enc = self.tok([p], return_tensors="pt")
            kw = dict(do_sample=True, temperature=temp, top_p=1.0) if temp > 0 else dict(do_sample=False)
            with torch.no_grad():
                o = self.model.generate(**enc, max_new_tokens=a.max_new, num_return_sequences=n, pad_token_id=self.tok.eos_token_id, **kw)
            o = o[:, enc["input_ids"].shape[1]:]
            res.append(self.tok.batch_decode(o, skip_special_tokens=True)); nt.append([int((r != self.tok.eos_token_id).sum()) for r in o])
        return res, nt

def phase_gen(a):
    df, idx = sl("train", a.train_off, a.n_train)
    g = Gen(a); prompts = [g.chat(df.problem[i]) for i in idx]
    path = os.path.join(a.work, "gen.jsonl"); t0 = time.time(); nun = nall = ncap = 0
    if os.path.exists(path): os.remove(path)
    for s in range(0, len(idx), 300):   # appended per chunk
        texts, nt = g(prompts[s:s + 300], a.k, 0.8, a.seed)
        with open(path, "a") as f:
            for i, tx, n in zip(idx[s:s + 300], texts, nt):
                ans = [extract(t) for t in tx]
                nun += sum(x is None for x in ans); nall += len(ans); ncap += sum(x >= a.max_new for x in n)
                f.write(json.dumps(dict(idx=i, q=df.problem[i], gold=float(df.gold[i]), texts=tx, ntok=n, ans=ans)) + "\n")
        print(f"gen chunk {s} {time.time()-t0:.0f}s unparsed {nun}/{nall} cap {ncap}", flush=True)
    with open(path) as f, gzip.open(os.path.join(a.out, "gen_answers.jsonl.gz"), "wt") as g2:
        for line in f:
            r = json.loads(line); g2.write(json.dumps({k: r[k] for k in ("idx", "gold", "ans", "ntok")}) + "\n")
    print(f"gen done {len(idx)} items {time.time()-t0:.0f}s unparsed {nun}/{nall} cap {ncap}", flush=True)

# ---------------- shared training data (identical for both arms) ----------------
def build_examples(work, cap, smoke=False):
    rows = [json.loads(l) for l in open(os.path.join(work, "gen.jsonl"))]
    rng = random.Random(2029); ex = []; st = Counter()
    for r in rows:
        lab = vote(r["ans"]); v = sum(same(x, lab) for x in r["ans"]) if lab is not None else 0
        if lab is None or v < (1 if smoke else 5): continue
        st["labelled"] += 1; st["label_correct"] += same(lab, r["gold"])
        ag = [(t, n) for t, n, x in zip(r["texts"], r["ntok"], r["ans"]) if same(x, lab)]
        dis = {}
        for t, x in zip(r["texts"], r["ans"]):
            if x is not None and not same(x, lab): dis.setdefault(t, x)
        if smoke and not dis: dis = {t: x for t, x in zip(r["texts"], r["ans"]) if t != ag[0][0]}   # smoke only: exercise training
        if not dis: continue
        st["usable_items"] += 1
        short = [p for p in ag if p[1] <= 1000]
        ref = max(short, key=lambda p: len(p[0]))[0] if short else min(ag, key=lambda p: p[1])[0]
        for y, x in dis.items():
            ex.append(dict(idx=r["idx"], q=r["q"], ref=ref, chosen=rng.choice(ag)[0], y=y,
                           y_correct=same(x, r["gold"]), lab_correct=same(lab, r["gold"])))
    rng.shuffle(ex); ex = ex[:cap]
    st = dict(st, examples=len(ex), label_precision_examples=sum(e["lab_correct"] for e in ex) / max(1, len(ex)),
              y_correct_rate=sum(e["y_correct"] for e in ex) / max(1, len(ex)), items_in_examples=len({e["idx"] for e in ex}))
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
    ex, st = build_examples(a.work, a.cap, a.smoke)
    print("examples", json.dumps(st), flush=True)
    json.dump(st, open(os.path.join(a.out, "examples_stats.json"), "w"), indent=1)
    cuda = torch.cuda.is_available(); dev = "cuda" if cuda else "cpu"
    bf = cuda and torch.cuda.is_bf16_supported(); adt = torch.bfloat16 if bf else torch.float16
    tok = AutoTokenizer.from_pretrained(a.model)
    END = tok.convert_tokens_to_ids("<|im_end|>")
    def pids(user):
        s = tok.apply_chat_template([{"role": "system", "content": SYS_COT}, {"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
        return tok(s, add_special_tokens=False)["input_ids"]
    def yids(t): return tok(t, add_special_tokens=False)["input_ids"][:a.max_y] + [END]
    TEACH = "{q}\n\nHere is a reference solution to this problem:\n\n{ref}\n\nNow write your own complete solution."
    data = []
    for e in ex:
        y = yids(e["y"])
        if a.arm == "DPO": data.append((pids(e["q"]), yids(e["chosen"]), y))
        else: data.append((pids(e["q"]), pids(TEACH.format(q=e["q"], ref=e["ref"])), y))
    torch.manual_seed(a.train_seed); t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=(adt if cuda else torch.float32)).to(dev)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for p in model.parameters():
        if p.requires_grad: p.data = p.data.float()
    def ylogits(p, y):   # logits at the positions that predict the y tokens: [len(y), V], fp32
        ids = torch.tensor([p + y], device=dev); K = len(y) + 1
        with torch.autocast("cuda", dtype=adt, enabled=cuda):
            try: lg = model(input_ids=ids, logits_to_keep=K).logits
            except TypeError: lg = model(input_ids=ids).logits
        return lg[0, -K:][:-1].float()
    def ylogp(p, y):
        return torch.gather(ylogits(p, y).log_softmax(-1), 1, torch.tensor(y, device=dev)[:, None]).squeeze(1)
    def kl_of(sp, tp, y):
        with torch.no_grad(), model.disable_adapter():
            vals, ix = ylogits(tp, y).log_softmax(-1).topk(a.topk, dim=-1)
        sg = ylogits(sp, y).log_softmax(-1).gather(1, ix)
        return (vals.exp() * (vals - sg)).sum(-1).mean()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    acc = 16; total = math.ceil(len(data) * a.epochs / acc); warm = max(1, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and not bf); step = 0; rng = random.Random(a.train_seed); hist = []
    probe = data[:16]
    def probe_kl():
        if a.arm != "UOP": return None
        model.eval()
        with torch.no_grad(): v = sum(kl_of(sp, tp, y).item() for sp, tp, y in probe) / max(1, len(probe))
        model.train(); return round(v, 4)
    kl0 = probe_kl(); print(f"{a.name} probe KL start {kl0}", flush=True)
    model.train()
    for ep in range(a.epochs):
        order = list(range(len(data))); rng.shuffle(order)
        for s, j in enumerate(order):
            if a.arm == "DPO":
                sp, yc, yr = data[j]
                with torch.no_grad(), model.disable_adapter():
                    rc, rr = ylogp(sp, yc).sum(), ylogp(sp, yr).sum()
                lc = ylogp(sp, yc); pc = lc.sum(); pr = ylogp(sp, yr).sum()
                margin = a.beta * ((pc - rc) - (pr - rr))
                dpo = -torch.nn.functional.logsigmoid(margin); nll = -lc.mean()
                loss = dpo + a.alpha * nll
                hist.append((dpo.item(), nll.item(), float(margin.item() > 0), margin.item() / a.beta))
            else:
                sp, tp, y = data[j]
                loss = kl_of(sp, tp, y); hist.append((loss.item(), 0.0, 0.0, 0.0))
            if not math.isfinite(hist[-1][0]): raise RuntimeError(f"non-finite loss at example {s}")
            scaler.scale(loss / acc).backward()
            if (s + 1) % acc == 0 or s + 1 == len(order):
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(); sched.step(); step += 1
                if step % 10 == 0 or a.smoke:
                    h = hist[-10 * acc:]; m4 = [sum(x[k] for x in h) / len(h) for k in range(4)]
                    print(f"{a.name} step {step}/{total} loss {m4[0]:.4f} nll {m4[1]:.4f} acc {m4[2]:.3f} margin {m4[3]:.3f} {time.time()-t0:.0f}s", flush=True)
    model.save_pretrained(os.path.join(a.work, f"lora_{a.name}"))
    h0, h1 = hist[:40] or [(0,) * 4], hist[-40:] or [(0,) * 4]
    log = dict(arm=a.arm, name=a.name, train_seed=a.train_seed, examples=len(data), steps=step, total=total, secs=round(time.time() - t0),
               first40=[round(sum(x[k] for x in h0) / len(h0), 4) for k in range(4)],
               last40=[round(sum(x[k] for x in h1) / len(h1), 4) for k in range(4)], probe_kl_start=kl0, probe_kl_end=probe_kl())
    json.dump(log, open(os.path.join(a.out, f"train_log_{a.name}.json"), "w"), indent=1)
    print(f"trained {a.name}: {json.dumps(log)} (loss, nll, pair-acc, logratio margin)", flush=True)

# ---------------- evaluation ----------------
def phase_eval(a):
    df, idx = sl("test", a.test_off, a.n_test)
    arms = [x for x in a.eval_arms.split(",") if x and (x in ("BASE", "MAJ8") or os.path.exists(os.path.join(a.work, f"lora_{x}")))]
    print("eval arms", arms, "items", len(idx), flush=True)
    g = Gen(a, lora=True); prompts = [g.chat(df.problem[i]) for i in idx]
    for j, arm in enumerate(arms):
        t0 = time.time()
        g.set_lora(None if arm in ("BASE", "MAJ8") else os.path.join(a.work, f"lora_{arm}"))
        n, temp = (8, 0.8) if arm == "MAJ8" else (1, 0.0)
        outs, nt = g(prompts, n, temp, a.seed + 1, lora_id=j + 1)
        rows = []
        for i, o, k in zip(idx, outs, nt):
            preds = [extract(t) for t in o]; pred = vote(preds) if arm == "MAJ8" else preds[0]
            rows.append(dict(idx=i, level=str(df.level[i]), subject=df.subject[i], gold=float(df.gold[i]), pred=pred,
                             correct=same(pred, float(df.gold[i])), ntok=sum(k), boxed=boxed(o[0]) is not None,
                             preds=preds if arm == "MAJ8" else None, tail=o[0][-300:]))
        with gzip.open(os.path.join(a.out, f"eval_{arm}.jsonl.gz"), "wt") as f:
            for r in rows: f.write(json.dumps(r) + "\n")
        print(f"eval {arm}: acc {sum(r['correct'] for r in rows)/len(rows):.4f} boxed {sum(r['boxed'] for r in rows)/len(rows):.3f} "
              f"tok/q {sum(r['ntok'] for r in rows)/len(rows):.0f} {time.time()-t0:.0f}s", flush=True)

# ---------------- driver ----------------
def run_phase(argv, tmo):
    p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--one"] + argv, start_new_session=True,
                         env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"))
    try: rc = p.wait(timeout=tmo)
    except subprocess.TimeoutExpired: rc = "timeout"
    try: os.killpg(p.pid, signal.SIGKILL)   # kill leftovers (vLLM EngineCore orphans, rg-recipe #102)
    except Exception: pass
    return rc

def flow(a, sm, T0):
    w = a.work + ("_smoke" if sm else ""); out = (a.work + "_smoke_out") if sm else a.out
    os.makedirs(w, exist_ok=True); os.makedirs(out, exist_ok=True)
    C = ["--work", w, "--out", out, "--backend", a.backend, "--model", a.model]
    C += ["--n_train", "8", "--n_test", "6", "--cap", "6", "--max_new", "256", "--smoke"] if sm else \
         ["--n_train", str(a.n_train), "--n_test", str(a.n_test), "--cap", str(a.cap), "--max_new", str(a.max_new)]
    left = lambda: a.job_min * 60 - (time.time() - T0)
    rcs = []
    def ph(argv, cap, need_min=0, retry=False):
        if not sm and left() < need_min * 60: print("SKIP (time guard)", " ".join(argv), flush=True); return "skip"
        tmo = 1200 if sm else max(300, min(cap, left() - 90))
        rc = run_phase(C + argv, tmo)   # argv last: its --max_new overrides C's
        if retry and rc not in (0, "timeout"): rc = run_phase(C + argv, tmo)
        print("PHASE", " ".join(argv), "rc", rc, f"(total {(time.time()-T0)/60:.0f} min)", flush=True); rcs.append(rc); return rc
    if ph(["--phase", "gen", "--seed", "41501"], 4800, retry=True) != 0: print("GEN FAILED", flush=True); return 1
    gm = ["--max_new", str(a.eval_max_new)] if not sm else []
    tr = lambda nm, arm, seed, need: ph(["--phase", "train", "--name", nm, "--arm", arm, "--train_seed", str(seed)], 2700, need, retry=True)
    tr("DPO1", "DPO", 41511, 0); tr("UOP1", "UOP", 41511, 0)
    ph(["--phase", "eval", "--eval_arms", "BASE,DPO1,UOP1", "--seed", "41520"] + gm, 3000, 0)
    tr("DPO2", "DPO", 41512, 75); tr("UOP2", "UOP", 41512, 45)
    ph(["--phase", "eval", "--eval_arms", "DPO2,UOP2", "--seed", "41520"] + gm, 2400, 12)
    ph(["--phase", "eval", "--eval_arms", "MAJ8", "--seed", "41520"] + gm, 2400, 15)
    return 1 if (sm and any(r != 0 for r in rcs)) else 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", action="store_true"); ap.add_argument("--phase"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--backend", default="hf" if FAKE else "vllm")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct" if FAKE else "Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--n_train", type=int, default=1800); ap.add_argument("--train_off", type=int, default=4000)
    ap.add_argument("--n_test", type=int, default=1000); ap.add_argument("--test_off", type=int, default=2200)
    ap.add_argument("--k", type=int, default=8); ap.add_argument("--max_new", type=int, default=1536)
    ap.add_argument("--eval_max_new", type=int, default=2048); ap.add_argument("--seed", type=int, default=41501)
    ap.add_argument("--cap", type=int, default=1200); ap.add_argument("--max_y", type=int, default=1536)
    ap.add_argument("--arm", default="UOP"); ap.add_argument("--name", default="X"); ap.add_argument("--train_seed", type=int, default=41511)
    ap.add_argument("--beta", type=float, default=0.1); ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--epochs", type=int, default=1); ap.add_argument("--topk", type=int, default=100)
    ap.add_argument("--eval_arms", default="BASE"); ap.add_argument("--job_min", type=int, default=int(os.environ.get("JOB_MIN", "210")))
    ap.add_argument("--work", default="/tmp/uopsd"); ap.add_argument("--out", default=HERE)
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
