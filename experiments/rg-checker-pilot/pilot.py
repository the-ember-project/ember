"""rg-checker-pilot (#103, exploratory): can Qwen2.5-1.5B write its own *checker* program for a proposed answer, giving
label-free pseudo-labels more precise than its own majority vote on Reasoning Gym? Candidates = the distinct PAL answers
(top 3 by vote) from rg-recipe's train-split gen (seed 6101, 60 items/task; cands.json, no gold inside).
For each (item, candidate): 3 checker programs (greedy + 2 at t=0.7), executed; verdict per program = last stdout line
True/False. Output: out/checks.jsonl.gz. Analysis (gold from rg-recipe gen_answers) is local: analyze.py.
FAKE=1: CPU logic test with canned outputs."""
import gzip, hashlib, json, os, re, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
FAKE = os.environ.get("FAKE") == "1"
OUT = os.path.join(HERE, "out") if not FAKE else "/tmp/rgc_fake"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
CHECK = ("Proposed answer: {a}\n\nWrite a Python program that checks whether the proposed answer is correct. Where possible, "
         "verify it directly against the conditions in the question (for example substitute it back, or simulate it step by "
         "step) instead of only solving the question again. The program must print only True or False.")

def run_code(text, timeout=5):
    m = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    code = m[0] if m else text
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code); path = f.name
    try: out = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception: out = ""
    try: os.unlink(path)
    except Exception: pass
    return out[-300:]

def verdict(out):
    try:
        last = (out or "").strip().splitlines()[-1].strip().strip(".").lower() if (out or "").strip() else ""
        return True if last == "true" else False if last == "false" else None
    except Exception:
        return None

def main():
    if os.environ.get("PYTHONHASHSEED") != "0":   # RG polynomial items depend on it (#101)
        os.execve(sys.executable, [sys.executable] + sys.argv, dict(os.environ, PYTHONHASHSEED="0"))
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    C = json.load(open(os.path.join(HERE, "cands.json")))
    if FAKE: C = C[:6]
    if not FAKE:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "reasoning-gym==0.1.19"], timeout=600, check=True)
    import reasoning_gym as rg
    tasks = sorted({c["task"] for c in C}, key=[c["task"] for c in C].index)
    D = {t: rg.create_dataset(t, seed=6101, size=60) for t in tasks}
    qs = {c["uid"]: D[c["task"]][c["i"]]["question"] for c in C}
    # same order as rg-recipe load_items -> its QHASH train 5466cccd38 (needs PYTHONHASHSEED=0)
    allq = "".join(D[t][i]["question"] for t in tasks for i in range(60))
    print("QHASH train", hashlib.md5(allq.encode()).hexdigest()[:10], "PYTHONHASHSEED", os.environ.get("PYTHONHASHSEED"), flush=True)
    jobs = [(c, a) for c in C for a, v in c["cands"]]
    if FAKE:
        texts = [["```python\nprint(True)\n```", "```python\nprint(False)\n```", "no code"] for _ in jobs]
    else:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        tok = AutoTokenizer.from_pretrained(MODEL)
        P = [tok.apply_chat_template([{"role": "user", "content": qs[c["uid"]] + "\n\n" + CHECK.format(a=a)}], tokenize=False,
                                     add_generation_prompt=True) for c, a in jobs]
        llm = LLM(MODEL, dtype="half", gpu_memory_utilization=0.85, max_model_len=4096, seed=20301)
        g = llm.generate(P, SamplingParams(n=1, temperature=0.0, max_tokens=768, seed=20301))
        s = llm.generate(P, SamplingParams(n=2, temperature=0.7, max_tokens=768, seed=20302))
        texts = [[x.outputs[0].text] + [o.text for o in y.outputs] for x, y in zip(g, s)]
        print(f"gen done {time.time()-t0:.0f}s", flush=True)
    flat = [x for t in texts for x in t]
    with ThreadPoolExecutor(16) as ex: outs = list(ex.map(run_code, flat))
    with gzip.open(os.path.join(OUT, "checks.jsonl.gz"), "wt") as f:
        for k, (c, a) in enumerate(jobs):
            o = outs[3 * k:3 * k + 3]
            f.write(json.dumps(dict(uid=c["uid"], task=c["task"], ans=a, v=[verdict(x) for x in o], outs=[x[-80:] for x in o],
                                    text0=texts[k][0][-1500:])) + "\n")
    vs = [verdict(x) for x in outs]
    print(f"done {time.time()-t0:.0f}s; checks {len(vs)}; True {vs.count(True)} False {vs.count(False)} None {vs.count(None)}", flush=True)

if __name__ == "__main__":
    main()
