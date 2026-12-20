"""bbh-match3b job A (#93, Modal L4): Qwen2.5-3B-Instruct reference arms on bbh-hybrid-swap's eval halves (22 BBH tasks,
125 items each, 'held' in run.py's swapped split). Arms: CoT greedy (S3G), 4 CoT samples t=0.8 (S3S), PAL greedy (S3P).
Same prompts, parsers and split as bbh-hybrid-swap (run.py copied unchanged). Fresh seed 9311.
In-job smoke (2 items/task, same model/settings) runs first; abort on failure. FAKE=1: CPU logic test with canned outputs."""
import gzip, json, os, sys, time, subprocess
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run as R
MODEL = os.environ.get("MODEL3B", "Qwen/Qwen2.5-3B-Instruct")
FAKE = bool(os.environ.get("FAKE"))

class G:
    def __init__(self):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        if not FAKE:
            from vllm import LLM
            self.llm = LLM(MODEL, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=2048, seed=9311)
    def chat(self, q, instr):
        return self.tok.apply_chat_template([{"role": "user", "content": q + "\n\n" + instr}], tokenize=False, add_generation_prompt=True)
    def __call__(self, prompts, n, temp, max_new):
        if FAKE:
            t = "```python\nprint('Yes')\n```" if max_new == 512 else "Step... So the answer is (A)."
            return [[t] * n for _ in prompts], [[10] * n for _ in prompts]
        from vllm import SamplingParams
        outs = self.llm.generate(prompts, SamplingParams(n=n, temperature=temp, max_tokens=max_new, seed=9311))
        return [[c.text for c in o.outputs] for o in outs], [[len(c.token_ids) for c in o.outputs] for o in outs]

def go(n_per, out, g):
    os.makedirs(out, exist_ok=True); t0 = time.time()
    items = [it for it in R.load_items(n_per) if it[2] == "held"]
    cp = [g.chat(q, R.cot_instr(t)) for _, t, _, q, _ in items]
    og, ng = g(cp, 1, 0.0, 1024)
    with gzip.open(os.path.join(out, "eval_S3G.jsonl.gz"), "wt") as f:
        for (uid, t, s, q, gold), o, n in zip(items, og, ng):
            f.write(json.dumps(dict(uid=uid, task=t, gold=gold, ans=R.parse_ans(o[0], t, q), ntok=n[0], tail=o[0][-300:])) + "\n")
    print(f"S3G done {time.time()-t0:.0f}s", flush=True)
    pp = [g.chat(q, R.pal_instr(t)) for _, t, _, q, _ in items]
    po, pn = g(pp, 1, 0.0, 512)
    with ThreadPoolExecutor(8) as ex: runs = list(ex.map(R.run_code, [o[0] for o in po]))
    with gzip.open(os.path.join(out, "eval_S3P.jsonl.gz"), "wt") as f:
        for (uid, t, s, q, gold), o, n, r in zip(items, po, pn, runs):
            f.write(json.dumps(dict(uid=uid, task=t, gold=gold, pal=R.parse_pal(q, r, t), ntok=n[0], out=r[-120:], text=o[0][-500:])) + "\n")
    print(f"S3P done {time.time()-t0:.0f}s", flush=True)
    ov, nv = g(cp, 4, 0.8, 1024)
    with gzip.open(os.path.join(out, "eval_S3S.jsonl.gz"), "wt") as f:
        for (uid, t, s, q, gold), o, n in zip(items, ov, nv):
            f.write(json.dumps(dict(uid=uid, task=t, gold=gold, ans=[R.parse_ans(x, t, q) for x in o], ntok=n)) + "\n")
    print(f"S3S done {time.time()-t0:.0f}s", flush=True)
    # quick summary
    rows = [json.loads(l) for l in gzip.open(os.path.join(out, "eval_S3G.jsonl.gz"), "rt")]
    acc = sum(r["ans"] == r["gold"] for r in rows) / len(rows); unp = sum(r["ans"] is None for r in rows) / len(rows)
    print(f"S3G micro acc {acc:.3f} unparsed {unp:.3f} n={len(rows)}", flush=True)
    return unp

def main():
    rc = 0
    try:
        if not FAKE:
            try: import vllm
            except ImportError: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], timeout=1200, check=True)
        g = G()
        unp = go(2, "/tmp/m3b_smoke", g)
        print(f"SMOKE ok (unparsed {unp:.2f})", flush=True)
        if unp > 0.6 and not FAKE: print("ABORT: smoke unparsed > 60%"); rc = 2
        elif not os.environ.get("SMOKE_ONLY"): go(125, os.path.join(HERE, "out3b") if not FAKE else "/tmp/m3b_fake", g)
    except BaseException:
        import traceback; traceback.print_exc(); rc = 1
    print("DONE", rc); sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)

if __name__ == "__main__":
    main()
