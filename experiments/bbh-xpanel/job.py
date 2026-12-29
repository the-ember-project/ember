"""bbh-xpanel (#110): does a cross-family panel of small (<=2B) open models out-vote Qwen2.5-1.5B's own majority on the
BBH language/logic GAP tasks? See README. Structure from bbh-rmpilot/job.py (same items, prompt, parser, sampling).
Qwen2.5-1.5B samples are reused from bbh-rmpilot (seed 10911); this job samples the other members.
Driver: `python job.py` (Kaggle 2xT4). Each phase runs in its own process group with a timeout and hard exit."""
import argparse, gzip, json, os, signal, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
GAP = ["date_understanding", "temporal_sequences", "logical_deduction_five_objects", "logical_deduction_seven_objects",
       "disambiguation_qa", "salient_translation_error_detection", "snarks"]
os.environ["TASKS_OVERRIDE"] = os.environ.get("TASKS_OVERRIDE") or ",".join(GAP)
sys.path.insert(0, HERE)
import bbhlib as B
MODELS = {"q3": "Qwen/Qwen3-1.7B", "sm": "HuggingFaceTB/SmolLM2-1.7B-Instruct", "ll": "unsloth/Llama-3.2-1B-Instruct",
          "gr": "ibm-granite/granite-3.3-2b-instruct"}   # gm (gemma-2) dropped in run 2: vLLM refuses fp16 for gemma2
GPU_PLAN = {"0": ["q3", "ll"], "1": ["sm", "gr"]}   # run 2: big-KV models (q3 114 KB/tok, sm 196 KB/tok) on different GPUs

def phase_gen(a):
    items = [x for x in B.load_items(a.n_per) if x[2] == "held"]
    name = MODELS[a.model]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    kw = {"enable_thinking": False} if a.model == "q3" else {}
    prompts = [tok.apply_chat_template([{"role": "user", "content": q + "\n\n" + B.cot_instr(t)}], tokenize=False,
                                       add_generation_prompt=True, **kw) for _, t, _, q, _ in items]
    print("PROMPT0", a.model, repr(prompts[0][-300:]), flush=True)
    t0 = time.time()
    # run 2: generate task by task and append, so a timeout keeps finished tasks (run 1 lost everything at the timeout)
    path = os.path.join(a.out, f"gen_{a.model}.jsonl.gz")
    if os.path.exists(path): os.remove(path)
    if a.backend == "vllm":
        from vllm import LLM, SamplingParams
        llm = LLM(name, dtype="half", gpu_memory_utilization=0.90, max_model_len=2048, seed=a.seed)
        def gen(ps):
            outs = llm.generate(ps, SamplingParams(n=a.k, temperature=0.8, top_p=1.0, max_tokens=a.max_new, seed=a.seed))
            return [[(c.text, len(c.token_ids)) for c in o.outputs] for o in outs]
    else:
        import torch
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32); torch.manual_seed(a.seed)
        def gen(ps):
            res = []
            for p in ps:
                ids = tok(p, return_tensors="pt", add_special_tokens=False)
                o = m.generate(**ids, max_new_tokens=a.max_new, do_sample=True, temperature=0.8, top_p=1.0, num_return_sequences=a.k)
                o = o[:, ids["input_ids"].shape[1]:]
                res.append([(tok.decode(r, skip_special_tokens=True), int(len(r))) for r in o])
            return res
    n_un = n_all = n_cap = 0
    for task in dict.fromkeys(t for _, t, _, _, _ in items):
        idx = [i for i, x in enumerate(items) if x[1] == task]
        res = gen([prompts[i] for i in idx])
        with gzip.open(path, "at") as f:
            for i, row in zip(idx, res):
                uid, t, s, q, gold = items[i]
                ans = [B.parse_ans(x, t, q) for x, _ in row]; n_un += sum(x is None for x in ans); n_all += len(ans)
                n_cap += sum(n >= a.max_new for _, n in row)
                f.write(json.dumps(dict(uid=uid, task=t, gold=gold, texts=[x for x, _ in row], ntok=[n for _, n in row], ans=ans)) + "\n")
        print(f"gen {a.model} task {task} {len(idx)} items {time.time()-t0:.0f}s unparsed {n_un}/{n_all} cap {n_cap}", flush=True)
        if a.show:
            for x, _ in res[0][:2]: print("TAIL", a.model, repr(x[-160:]), flush=True)
    print(f"gen {a.model} done {len(items)} items {time.time()-t0:.0f}s unparsed {n_un}/{n_all} cap {n_cap}", flush=True)

def run_phase(argv, tmo, gpu="0"):
    e = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--one"] + argv, start_new_session=True, env=e)
    return p, tmo, argv
def finish(h):
    p, tmo, argv = h
    try: rc = p.wait(timeout=tmo)
    except subprocess.TimeoutExpired: rc = "timeout"
    try: os.killpg(p.pid, signal.SIGKILL)   # kill leftovers (vLLM EngineCore orphans, rg-recipe #102)
    except Exception: pass
    print("PHASE", " ".join(argv[:4]), "rc", rc, flush=True); return rc

def worker(gpu, models, full, t_start, budget_s):
    """runs on its own thread: each model on this GPU in turn; one retry; skips if the job's time budget is nearly used"""
    for m in models:
        if time.time() - t_start > budget_s - 20 * 60: print("SKIP (time guard)", m, flush=True); continue
        rc = finish(run_phase(["--phase", "gen", "--model", m] + full, 3300, gpu))
        if rc != 0 and rc != "timeout" and time.time() - t_start < budget_s - 40 * 60:   # no retry after a timeout
            finish(run_phase(["--phase", "gen", "--model", m] + full, 3300, gpu))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", action="store_true"); ap.add_argument("--smoke_cpu", action="store_true")
    ap.add_argument("--phase"); ap.add_argument("--model", default="q3"); ap.add_argument("--n_per", type=int, default=125)
    ap.add_argument("--k", type=int, default=2); ap.add_argument("--max_new", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=11011); ap.add_argument("--backend", default="vllm")
    ap.add_argument("--out", default=HERE); ap.add_argument("--job_min", type=int, default=115); ap.add_argument("--work", default="/tmp/xp"); ap.add_argument("--show", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.one:
        rc = 0
        try: {"gen": phase_gen}[a.phase](a)
        except BaseException:
            import traceback; traceback.print_exc(); rc = 1
        sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)
    if a.smoke_cpu:
        os.environ["TASKS_OVERRIDE"] = "snarks"
        o = ["--out", "/tmp/xp_smoke", "--backend", "hf", "--n_per", "1", "--k", "2", "--max_new", "40"]
        for m in ("ll", "q3"): finish(run_phase(["--phase", "gen", "--model", m] + o, 900))
        return
    t_start = time.time()
    try:
        import vllm  # noqa
    except ImportError:
        try: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], timeout=1500, check=True)
        except Exception as e: print("pip failed:", repr(e)[:300], flush=True)
    try: import cutlass  # noqa  (vLLM 0.34+ warmup imports cutlass, missing on Kaggle)
    except Exception: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nvidia-cutlass-dsl"], timeout=600, check=False)
    os.system(f"{sys.executable} -m pip list 2>/dev/null | grep -iE '^(torch|vllm|transformers) '")
    # in-job smoke: every model with the main run's settings (dtype, util, max_model_len) on a tiny slice; drop failures
    sm = ["--out", "/tmp/smoke", "--n_per", "2", "--k", "2", "--show"]   # run 2: main max_new (1024); run 1 smoked at 128
    plan = {}
    for g, ms in GPU_PLAN.items():
        ok = []
        for m in ms:
            if finish(run_phase(["--phase", "gen", "--model", m] + sm, 900, g)) == 0: ok.append(m)
            else: print("SMOKE FAILED", m, flush=True)
        plan[g] = ok
    print("SMOKE plan", plan, flush=True)
    import threading
    full = ["--out", a.out, "--n_per", str(a.n_per)]
    th = [threading.Thread(target=worker, args=(g, ms, full, t_start, a.job_min * 60)) for g, ms in plan.items()]
    for t in th: t.start()
    for t in th: t.join()
    print("DONE", flush=True)

if __name__ == "__main__":
    main()
