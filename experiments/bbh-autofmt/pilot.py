"""bbh-autofmt pilot (#83, exploratory): can BASE Qwen2.5-1.5B choose its own format (Python program vs step-by-step text)
per BBH item, and is the format choice / format-level vote informative? Reuses bbh-hybrid's run.py (items, Gen, parsers).
All 250 items (train + held halves) of the 22 hybrid tasks. AUTO-A (hinted) greedy + K samples (T=0.8); AUTO-B (unhinted) greedy."""
import argparse, gzip, json, os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run as R

def auto_instr(t, hint=True):
    pal = R.pal_instr(t, "P0")
    r = re.search(r"prints only the final answer: (.*?)\. Output only", pal).group(1)
    r = re.sub(r"^print\s+", "", r)
    f = R.FMT.get(t, "the option letter in parentheses, e.g. (A)")
    how = ("Choose the better method for this problem. If it needs exact counting, arithmetic, or tracking a changing state, "
           "write a short Python program in one ```python block") if hint else \
          "You may either write a short Python program in one ```python block"
    return (f"{how} that prints only the final answer: {r}. Otherwise, think step by step and end with a line of the form "
            f"'So the answer is X.' where X is {f}.") if hint else \
           (f"{how} that prints only the final answer: {r}; or think step by step and end with a line of the form "
            f"'So the answer is X.' where X is {f}. Use whichever method is more reliable for this problem.")

def is_code(text): return bool(re.search(r"```(?:python)?\n.*?```", text, re.S)) or text.lstrip().startswith(("def ", "import ", "from "))

def score(texts, t, q):
    code = [is_code(x) for x in texts]
    with ThreadPoolExecutor(16) as ex: outs = list(ex.map(lambda x: R.run_code(x[0], timeout=5) if x[1] else "", zip(texts, code)))
    ans = []   # code answer if the program prints a parseable answer; else the text's stated answer (mixed outputs)
    for x, c, o in zip(texts, code, outs):
        p = R.parse_pal(q, o, t) if c else None
        ans.append(p if p is not None else R.parse_ans(x, t, q))
    return ans, ["P" if c else "C" for c in code]

def phase(a):
    items = R.load_items(a.n_per)[a.shard::a.nshard]
    g = R.Gen(a); t0 = time.time()
    pa = [g.chat(q, auto_instr(t, True)) for _, t, _, q, _ in items]
    pb = [g.chat(q, auto_instr(t, False)) for _, t, _, q, _ in items]
    oa, na = g(pa, 1, 0.0); ob, nb = g(pb, 1, 0.0); os_, ns = g(pa, a.k, 0.8)
    print(f"gen done {time.time()-t0:.0f}s", flush=True)
    with gzip.open(os.path.join(a.out, f"auto.s{a.shard}.jsonl.gz"), "wt") as f:
        for j, (uid, t, s, q, gold) in enumerate(items):
            try:
                A, FA = score(oa[j] + ob[j] + os_[j], t, q)
            except Exception as e:
                A, FA = [None] * (2 + a.k), ["?"] * (2 + a.k)
            f.write(json.dumps(dict(uid=uid, task=t, split=s, gold=gold, ga=A[0], gb=A[1], s=A[2:], fga=FA[0], fgb=FA[1], fs=FA[2:],
                                    ntok=na[j] + nb[j] + ns[j], ta=oa[j][0][-300:], tb=ob[j][0][-200:])) + "\n")
    print(f"phase done {time.time()-t0:.0f}s", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all"); ap.add_argument("--backend", default="auto"); ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--n_per", type=int, default=125); ap.add_argument("--k", type=int, default=6); ap.add_argument("--max_new", type=int, default=1024)
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--seed", type=int, default=8301)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--out", default=HERE); ap.add_argument("--work", default="/tmp/autofmt")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.phase == "auto":
        rc = 0
        try: phase(a)
        except BaseException:
            import traceback; traceback.print_exc(); rc = 1
        sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)
    T0 = time.time(); LIMIT = float(os.environ.get("JOB_MIN", "95")) * 60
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
    me = [sys.executable, os.path.abspath(__file__), "--backend", a.backend, "--model", a.model]
    def go(sm):
        out = (a.work + "_smoke_out") if sm else a.out; os.makedirs(out, exist_ok=True); n = max(1, min(ngpu, 2)); ps = []
        for i in range(n):
            e = dict(os.environ); e["MASTER_PORT"] = str(29500 + i)
            if ngpu: e["CUDA_VISIBLE_DEVICES"] = str(i)
            ex = ["--k", "2", "--max_new", "256", "--n_per", "1"] if sm else ["--n_per", str(a.n_per), "--k", str(a.k)]
            ps.append(subprocess.Popen(me + ["--phase", "auto", "--shard", str(i), "--nshard", str(n), "--seed", str(a.seed + i), "--out", out] + ex, env=e))
        rcs = []
        for p in ps:
            try: rcs.append(p.wait(timeout=1500 if sm else max(600, LIMIT - (time.time() - T0))))
            except subprocess.TimeoutExpired: p.kill(); rcs.append(-9)
        print(f"{'SMOKE ' if sm else ''}AUTO rcs={rcs} (total {(time.time()-T0)/60:.0f} min)", flush=True); return max(rcs)
    if go(True) != 0: print("smoke failed"); sys.stdout.flush(); os._exit(1)
    if os.environ.get("SMOKE_ONLY"): print("SMOKE_ONLY done"); sys.stdout.flush(); os._exit(0)
    rc = go(False); print("DONE", rc); sys.stdout.flush(); os._exit(0)

if __name__ == "__main__":
    main()
