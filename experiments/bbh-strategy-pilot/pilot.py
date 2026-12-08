"""bbh-strategy-pilot (exploratory): do generic *strategy* prompts make the 1.5B model write better programs on BBH tasks where
the tracking-flavoured PAL prompt (P0, used in bbh-paltrain/paltransfer) fails? Gen only, train halves, no training.
Prompts: P0 (simulate with state variables), SEARCH (enumerate candidates, check all facts), DATA (facts into data structures),
PLAIN (just compute). Each: greedy + K samples @T=0.8. Reports per task x prompt: greedy acc, sample acc, unmatched rate;
and the cross-prompt plurality label (all prompts' samples) precision/coverage."""
import os, sys, json, gzip, time, subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
TASKS = ["logical_deduction_three_objects", "logical_deduction_five_objects", "date_understanding", "temporal_sequences",
         "reasoning_about_colored_objects", "penguins_in_a_table", "navigate", "tracking_shuffled_objects_seven_objects"]
os.environ.setdefault("TASKS_OVERRIDE", ",".join(TASKS))
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import base
from base import load_items, Gen, run_code, parse_pal
TAIL = "print only the text of the correct option (not the letter). Output only the code in one ```python block."
PROMPTS = {
 "P0": base.PAL,
 "SEARCH": "Write a short Python program that solves this by systematic search: enumerate every possible candidate (for example "
           "every ordering with itertools.permutations, or every option), check each candidate against all the stated facts, and " + TAIL,
 "DATA": "Write a short Python program that first records every given fact in Python data structures (lists, dicts or datetime "
         "objects), then computes the answer from them, and " + TAIL,
 "PLAIN": "Write a short Python program that computes the answer and " + TAIL,
}
def instr(p, t):
    s = PROMPTS[p]
    return s.replace("print the text of the correct option (not the letter)", "print exactly Yes or No").replace(
        "print only the text of the correct option (not the letter)", "print only Yes or No") if t == "navigate" else s

class A: pass
def main():
    a = A(); a.model = os.environ.get("MODEL", "Qwen/Qwen2.5-1.5B-Instruct"); a.seed = 6701; a.max_new = int(os.environ.get("MAX_NEW", "512")); a.bs = 32
    n_per = int(os.environ.get("N_PER", "125")); K = int(os.environ.get("K", "4"))
    a.backend = os.environ.get("BACKEND", "vllm")
    if a.backend == "vllm":
        # run 1 (12-08) died: vLLM 0.34 kernel warmup imports `cutlass` (nvidia-cutlass-dsl), missing on Kaggle.
        # Install it, smoke-test vLLM in a subprocess, fall back to HF transformers if it still fails.
        try:
            try: import vllm
            except ImportError: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], timeout=1200, check=True)
            try: import cutlass
            except Exception: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nvidia-cutlass-dsl"], timeout=600, check=False)
            subprocess.run([sys.executable, "-c", "from vllm import LLM, SamplingParams; "
                            f"l=LLM('{a.model}', dtype='half', max_model_len=1024, gpu_memory_utilization=0.5); "
                            "print('VLLM_OK', l.generate(['2+2='], SamplingParams(max_tokens=8))[0].outputs[0].text)"], timeout=900, check=True)
        except Exception as e:
            print("vLLM unavailable, falling back to HF:", repr(e)[:300], flush=True); a.backend = "hf"
        print("backend=", a.backend, flush=True)
    items = [x for x in load_items(n_per) if x[2] == "train"]
    g = Gen(a); t0 = time.time(); rows = {x[0]: dict(uid=x[0], task=x[1], gold=x[4], P={}) for x in items}
    for p in PROMPTS:
        pp = [g.chat(q, instr(p, t)) for _, t, _, q, _ in items]
        gt, gn = g(pp, 1, 0.0); st, sn = g(pp, K, 0.8)
        texts = [t for i in range(len(items)) for t in gt[i] + st[i]]
        with ThreadPoolExecutor(8) as ex: outs = list(ex.map(run_code, texts))
        m = 1 + K
        for j, (uid, t, s, q, gold) in enumerate(items):
            po = outs[j * m:(j + 1) * m]
            rows[uid]["P"][p] = dict(ans=[parse_pal(q, o, t) for o in po], ntok=gn[j] + sn[j], texts=gt[j] + st[j], outs=[o[-80:] for o in po])
        print(f"prompt {p} done {time.time()-t0:.0f}s", flush=True)
        R = list(rows.values())  # save after every prompt so a timeout keeps finished prompts
        with gzip.open(os.path.join(HERE, "pilot_gen.jsonl.gz"), "wt") as f:
            for r in R: f.write(json.dumps(r) + "\n")
    summarize(R)

def summarize(R):
    lines = []; P = [p for p in PROMPTS if all(p in r["P"] for r in R)]
    lines.append("task | n | per prompt: greedy / sample acc / unmatched% (samples) | cross-prompt vote (>=40% of all samples): cov, prec | best-prompt vote (own K+1, >=50%): cov, prec")
    for t in sorted({r["task"] for r in R}):
        rr = [r for r in R if r["task"] == t]; parts = []
        for p in P:
            gr = sum(r["P"][p]["ans"][0] == r["gold"] for r in rr) / len(rr)
            sa = [x for r in rr for x in r["P"][p]["ans"][1:]]
            parts.append(f"{p} {100*gr:.0f}/{100*sum(x == g for r in rr for x, g in zip(r['P'][p]['ans'][1:], [r['gold']]*99))/max(1,len(sa)):.0f}/{100*sum(x is None for x in sa)/max(1,len(sa)):.0f}")
        def vote(r, ps, thr):
            allv = [x for p in ps for x in r["P"][p]["ans"]]; c = Counter(x for x in allv if x)
            if not c: return None
            l, v = c.most_common(1)[0]; return l if v >= thr * len(allv) else None
        L = [(r, vote(r, P, 0.4)) for r in rr]; Lc = [(r, l) for r, l in L if l]
        best = []
        for p in P:
            Lp = [(r, vote(r, [p], 0.5)) for r in rr]; Lpc = [(r, l) for r, l in Lp if l]
            best.append(f"{p}:{len(Lpc)/len(rr):.2f},{sum(l == r['gold'] for r, l in Lpc)/max(1,len(Lpc)):.2f}")
        lines.append(f"{t[:32]:32s} | {len(rr)} | " + " ; ".join(parts) + f" | {len(Lc)/len(rr):.2f}, {sum(l == r['gold'] for r, l in Lc)/max(1,len(Lc)):.2f} | " + " ".join(best))
    s = "\n".join(lines); print(s); open(os.path.join(HERE, "pilot_summary.txt"), "w").write(s + "\n")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summarize":
        summarize([json.loads(l) for l in gzip.open(os.path.join(HERE, "pilot_gen.jsonl.gz"), "rt")])
    else:
        try: main()
        except BaseException:
            import traceback; traceback.print_exc(); sys.stdout.flush(); os._exit(1)
        sys.stdout.flush(); os._exit(0)
