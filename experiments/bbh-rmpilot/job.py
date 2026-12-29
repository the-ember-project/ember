"""bbh-rmpilot (#109): does a free 1.7B outcome reward model (Skywork-Reward-V2-Qwen3-1.7B) pick better 1.5B CoT samples
than the model's own majority on the BBH language/logic tasks where Qwen2.5-1.5B trails 3B? See README.
Structure from math-verify/job.py; BBH loading/prompt/parser from bbh-m5settle (copied as bbhlib.py).
Driver: `python job.py` (Kaggle). Each phase runs in its own process group with a timeout and hard exit."""
import argparse, gzip, json, math, os, random, signal, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
GAP = ["date_understanding", "temporal_sequences", "logical_deduction_five_objects", "logical_deduction_seven_objects",
       "disambiguation_qa", "salient_translation_error_detection", "snarks"]   # S3G - max(HG2, CV10) >= 8 in bbh-m5settle
os.environ["TASKS_OVERRIDE"] = os.environ.get("TASKS_OVERRIDE") or ",".join(GAP)
sys.path.insert(0, HERE)
import bbhlib as B
RMS = {"rm17": "Skywork/Skywork-Reward-V2-Qwen3-1.7B", "rm06": "Skywork/Skywork-Reward-V2-Qwen3-0.6B"}
POLICY = "Qwen/Qwen2.5-1.5B-Instruct"

def phase_gen(a):
    items = [x for x in B.load_items(a.n_per) if x[2] == "held"]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(POLICY)
    prompts = [tok.apply_chat_template([{"role": "user", "content": q + "\n\n" + B.cot_instr(t)}], tokenize=False, add_generation_prompt=True)
               for _, t, _, q, _ in items]
    t0 = time.time()
    if a.backend == "vllm":
        from vllm import LLM, SamplingParams
        llm = LLM(POLICY, dtype="half", gpu_memory_utilization=0.85, max_model_len=2048, seed=a.seed)
        outs = llm.generate(prompts, SamplingParams(n=a.k, temperature=0.8, top_p=1.0, max_tokens=a.max_new, seed=a.seed))
        res = [[(c.text, len(c.token_ids)) for c in o.outputs] for o in outs]
    else:
        import torch
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(POLICY, dtype=torch.float32); torch.manual_seed(a.seed); res = []
        for p in prompts:
            ids = tok(p, return_tensors="pt")
            o = m.generate(**ids, max_new_tokens=a.max_new, do_sample=True, temperature=0.8, top_p=1.0, num_return_sequences=a.k)
            o = o[:, ids["input_ids"].shape[1]:]
            res.append([(tok.decode(r, skip_special_tokens=True), int((r != tok.pad_token_id).sum())) for r in o])
    with gzip.open(os.path.join(a.out, "gen.jsonl.gz"), "wt") as f:
        for (uid, t, s, q, gold), row in zip(items, res):
            f.write(json.dumps(dict(uid=uid, task=t, q=q, gold=gold, texts=[x for x, _ in row], ntok=[n for _, n in row],
                                    ans=[B.parse_ans(x, t, q) for x, _ in row])) + "\n")
    print(f"gen done {len(res)} items {time.time()-t0:.0f}s", flush=True)

def phase_rm(a):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    rows = [json.loads(l) for l in gzip.open(os.path.join(a.out, "gen.jsonl.gz"), "rt")]
    cuda = torch.cuda.is_available(); dev = "cuda" if cuda else "cpu"
    tok = AutoTokenizer.from_pretrained(RMS[a.rm]); tok.padding_side = "right"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    def load(dt): return AutoModelForSequenceClassification.from_pretrained(RMS[a.rm], dtype=dt, num_labels=1).to(dev).eval()
    jobs = []
    for r in rows:   # the RM sees the user turn exactly as the policy did (question + CoT instruction) and the full response
        t = r["task"]
        for j, x in enumerate(r["texts"]):
            s = tok.apply_chat_template([{"role": "user", "content": r["q"] + "\n\n" + B.cot_instr(t)}, {"role": "assistant", "content": x}], tokenize=False)
            jobs.append((r["uid"], j, s))
    def score(model, subset, bs):
        res = {}
        subset = sorted(subset, key=lambda x: len(x[2]))
        for b in range(0, len(subset), bs):
            ch = subset[b:b + bs]
            enc = tok([c[2] for c in ch], return_tensors="pt", padding=True, truncation=True, max_length=3584, add_special_tokens=False).to(dev)
            with torch.no_grad(): lg = model(**enc).logits[:, 0].float().cpu().tolist()
            for c, v in zip(ch, lg): res[(c[0], c[1])] = v
        return res
    t0 = time.time(); m = load(torch.float16 if cuda else torch.float32)
    res = score(m, jobs, a.rm_bs)
    bad = [j for j in jobs if not math.isfinite(res[(j[0], j[1])])]
    print(f"rm {a.rm}: {len(jobs)} scored in {time.time()-t0:.0f}s, non-finite {len(bad)}", flush=True)
    if bad:
        del m
        if cuda: torch.cuda.empty_cache()
        res.update(score(load(torch.float32), bad, 2))
    nonfin = sum(not math.isfinite(v) for v in res.values())
    out = {"n_nonfinite_fp16": len(bad), "n_nonfinite_final": nonfin,
           "scores": {r["uid"]: [res[(r["uid"], j)] for j in range(len(r["texts"]))] for r in rows}}
    json.dump(out, open(os.path.join(a.out, f"rm_{a.rm}.json"), "w"))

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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", action="store_true"); ap.add_argument("--smoke_cpu", action="store_true")
    ap.add_argument("--phase"); ap.add_argument("--rm", default="rm17"); ap.add_argument("--n_per", type=int, default=125)
    ap.add_argument("--k", type=int, default=8); ap.add_argument("--max_new", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=10911); ap.add_argument("--backend", default="vllm")
    ap.add_argument("--rm_bs", type=int, default=8); ap.add_argument("--out", default=HERE); ap.add_argument("--work", default="/tmp/rmp")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.one:
        rc = 0
        try: {"gen": phase_gen, "rm": phase_rm}[a.phase](a)
        except BaseException:
            import traceback; traceback.print_exc(); rc = 1
        sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)
    if a.smoke_cpu:
        o = ["--out", "/tmp/rmp_smoke", "--backend", "hf", "--n_per", "1", "--k", "2", "--max_new", "40"]
        os.environ["TASKS_OVERRIDE"] = "snarks"
        finish(run_phase(["--phase", "gen"] + o, 900)); finish(run_phase(["--phase", "rm", "--rm", "rm06"] + o, 900)); return
    try:
        import vllm  # noqa
    except ImportError:
        try: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], timeout=1500, check=True)
        except Exception as e: print("pip failed:", repr(e)[:300], flush=True)
    try: import cutlass  # noqa  (vLLM 0.34 warmup imports cutlass, missing on Kaggle)
    except Exception: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nvidia-cutlass-dsl"], timeout=600, check=False)
    os.system(f"{sys.executable} -m pip list 2>/dev/null | grep -iE '^(torch|vllm|transformers) '")
    # in-job smoke on a tiny slice with the main run's settings: every phase, every model; abort on any failure
    sm = ["--out", "/tmp/smoke", "--n_per", "2", "--k", "2", "--max_new", "128"]
    if finish(run_phase(["--phase", "gen"] + sm, 1200)) != 0: print("SMOKE FAILED gen (no HF fallback: too slow)"); return
    for rm in ("rm17", "rm06"):
        if finish(run_phase(["--phase", "rm", "--rm", rm] + sm, 900)) != 0: print("SMOKE FAILED rm", rm); return
    print("SMOKE OK", flush=True)
    full = ["--out", a.out, "--n_per", str(a.n_per)]
    rc = finish(run_phase(["--phase", "gen"] + full, 1800))
    if rc != 0: rc = finish(run_phase(["--phase", "gen"] + full, 1800))
    if rc != 0: print("gen failed twice; stopping", flush=True); return
    h1 = run_phase(["--phase", "rm", "--rm", "rm17"] + full, 2400, gpu="0")   # primary RM on GPU0, 0.6B (exploratory) on GPU1
    h2 = run_phase(["--phase", "rm", "--rm", "rm06"] + full, 1800, gpu="1")
    if finish(h1) != 0: finish(run_phase(["--phase", "rm", "--rm", "rm17"] + full, 2400, gpu="0"))
    finish(h2)
    print("DONE", flush=True)

if __name__ == "__main__":
    main()
