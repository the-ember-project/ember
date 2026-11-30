"""m3-dpo-sampo2 Kaggle driver (copy of m3-dpo-len2/lab.py): two pipelines, one per T4 (own generation sample each), 3000 q, cap 2000.
A (GPU0): gen seed 5053 -> P2 (PLAIN, DPO) -> SP2 (PLAIN, SamPO), train seed 7103 -> eval BASE,P2,SP2 on the full test.
B (GPU1): gen seed 5054 -> P3 (PLAIN, DPO) -> SP3 (PLAIN, SamPO), train seed 7104 -> eval BASE,P3,SP3.
Tiny smoke of every phase inside the job first. `python lab.py --cpu_smoke` = CPU check with 0.5B / HF backend."""
import os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); RUN = os.path.join(HERE, "run.py")
T0 = time.time(); LIMIT = float(os.environ.get("JOB_MIN", "178"))
EST_TRAIN = 45   # min per 3000-q training on a T4 (m3-dpo-label: 125 steps ~33 min)

def pipes(tiny):
    T = ["--split", "test", "--tag", "test_"]
    out = []
    for name, gpu, gseed, tseed, arms in (("A", 0, 5053, 7103, [("P2", ["--variant", "MIXR"]), ("SP2", ["--variant", "MIXR", "--loss", "sampo"])]),
                                         ("B", 1, 5054, 7104, [("P3", ["--variant", "MIXR"]), ("SP3", ["--variant", "MIXR", "--loss", "sampo"])])):
        sfx = "_smoke" if tiny else ""
        c = ["--work", f"/tmp/w{name}{sfx}", "--out", (f"/tmp/o{name}{sfx}" if tiny else os.path.join(HERE, name)), "--seed", str(gseed)]
        steps = [("gen", ["--phase", "gen"] + c)]
        steps += [(f"train_{nm}", ["--phase", "train", "--name", nm, "--train_seed", str(tseed), "--cap", "2000"] + ex + c) for nm, ex in arms]
        steps += [("eval", ["--phase", "eval", "--eval_arms", ",".join(["BASE"] + [nm for nm, _ in arms])] + T + c)]
        out.append((name, gpu, steps))
    return out

def run_pipe(name, gpu, steps, extra, tiny, ngpu):
    env = dict(os.environ)
    if ngpu >= 2: env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    if tiny: env.update(MIXR_MINV="1", ANCHOR_MIN_PAL="0")
    for st, args in steps:
        el = (time.time() - T0) / 60
        if st.startswith("train") and not tiny and el + EST_TRAIN + 15 > LIMIT:
            print(f"{name} SKIP {st}: {el:.0f} min elapsed", flush=True); continue
        for attempt in range(2):
            t0 = time.time()
            try:
                rc = subprocess.run([sys.executable, RUN] + args + extra, env=env, timeout=(1500 if tiny else 9000)).returncode
            except subprocess.TimeoutExpired:
                rc = -9
            print(f"{'SMOKE ' if tiny else ''}{name} {st} gpu{gpu} attempt {attempt} rc={rc} {time.time()-t0:.0f}s (total {(time.time()-T0)/60:.0f} min)", flush=True)
            if rc == 0 or st.startswith("train"): break
            time.sleep(20)
        if rc != 0 and st == "gen": return 1
        if rc != 0 and tiny: return 1
    return 0

def main():
    cpu = "--cpu_smoke" in sys.argv
    ngpu, backend = 0, "hf"
    if not cpu:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "peft"], timeout=1500, check=False)
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
        import torch
        ngpu = torch.cuda.device_count()
        r = subprocess.run([sys.executable, "-c", "from vllm import LLM, SamplingParams; l=LLM('Qwen/Qwen2.5-1.5B-Instruct', dtype='half', "
                            "max_model_len=1024, gpu_memory_utilization=0.5); print('VLLM_OK', l.generate(['2+2='], SamplingParams(max_tokens=8))[0].outputs[0].text)"],
                           timeout=900)
        if r.returncode != 0: print("vLLM unavailable; stopping to save quota", flush=True); sys.exit(1)
        backend = "vllm"
    print(f"backend={backend} ngpu={ngpu}", flush=True)
    for tiny in (True, False):
        if cpu and not tiny: break
        if tiny:
            extra = ["--backend", backend, "--n_train", "16", "--n_test", "4"]
            if cpu: extra = ["--backend", "hf", "--model", "Qwen/Qwen2.5-0.5B-Instruct", "--n_train", "8", "--k_cot", "3", "--k_pal", "2",
                             "--max_new", "128", "--n_test", "2"]
        else:
            extra = ["--backend", backend, "--n_train", "3000"]
        P = pipes(tiny)
        if ngpu >= 2:
            with ThreadPoolExecutor(2) as ex: rcs = list(ex.map(lambda p: run_pipe(*p, extra, tiny, ngpu), P))
        else:
            rcs = [run_pipe(*p, extra, tiny, ngpu) for p in P]
        print(("SMOKE " if tiny else "") + f"pipelines rc={rcs} {(time.time()-T0)/60:.0f} min", flush=True)
        if tiny and any(rcs): print("smoke failed; stopping before the full run", flush=True); sys.stdout.flush(); os._exit(1)
    print("DONE", flush=True); sys.stdout.flush(); os._exit(0)

if __name__ == "__main__":
    main()
