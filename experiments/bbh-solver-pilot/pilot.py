"""bbh-solver-pilot (#96, exploratory, Modal L4): 1.5B PAL with vs without a generic constraint-solver helper on 6 logic
tasks, swap train halves. Arms C (CoT greedy), P (PAL P0), D (P0 + itertools demo), H (P0 + solve() helper + demo).
FAKE=1: CPU logic test with canned outputs. See README."""
import gzip, json, os, random, re, subprocess, sys, tempfile, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import swaprun as R
MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
FAKE = bool(os.environ.get("FAKE"))
TASKS = ["logical_deduction_three_objects", "logical_deduction_five_objects", "logical_deduction_seven_objects",
         "temporal_sequences", "date_understanding", "web_of_lies"]
SEED = 9611

HELPER = '''import itertools, datetime
def solve(variables, domain, constraints, distinct=False):
    """All assignments {variable: value} (values from domain) satisfying every constraint (functions of the dict)."""
    variables = list(variables); domain = list(domain); sols = []
    if len(domain) < len(variables): distinct = False
    it = itertools.permutations(domain, len(variables)) if distinct else itertools.product(domain, repeat=len(variables))
    for vals in it:
        s = dict(zip(variables, vals))
        ok = True
        for c in constraints:
            try:
                if not c(s): ok = False; break
            except Exception:
                ok = False; break
        if ok: sols.append(s)
    return sols
'''
HDOC = ("\n\nA helper function is already defined (do not define or import it): "
        "solve(variables, domain, constraints, distinct=False) returns the list of all solutions, each a dict "
        "{variable: value} with values from domain, that satisfy every constraint; each constraint is a function that "
        "takes the solution dict and returns True or False; distinct=True makes all values different. "
        "Use numbers for positions or orders and True/False for truth values. The datetime module is also available.")
DEMO_Q = ("Kim, Lee and Max ran a race and finished in three different places. Lee finished before Kim. "
          "Kim did not finish last. Who finished last?\nOptions:\n(A) Kim finished last\n(B) Lee finished last\n(C) Max finished last")
DEMO_D = """```python
import itertools
runners = ["Kim", "Lee", "Max"]
options = {
    "Kim finished last": lambda s: s["Kim"] == 3,
    "Lee finished last": lambda s: s["Lee"] == 3,
    "Max finished last": lambda s: s["Max"] == 3,
}
solutions = []
for places in itertools.permutations([1, 2, 3]):
    s = dict(zip(runners, places))  # place 1 = first
    if s["Lee"] < s["Kim"] and s["Kim"] != 3:
        solutions.append(s)
for text, holds in options.items():
    if solutions and all(holds(s) for s in solutions):
        print(text)
```"""
DEMO_H = """```python
runners = ["Kim", "Lee", "Max"]
constraints = [
    lambda s: s["Lee"] < s["Kim"],
    lambda s: s["Kim"] != 3,
]
solutions = solve(runners, [1, 2, 3], constraints, distinct=True)  # place 1 = first
options = {
    "Kim finished last": lambda s: s["Kim"] == 3,
    "Lee finished last": lambda s: s["Lee"] == 3,
    "Max finished last": lambda s: s["Max"] == 3,
}
for text, holds in options.items():
    if solutions and all(holds(s) for s in solutions):
        print(text)
```"""

def load_items():
    from huggingface_hub import hf_hub_download
    import pandas as pd
    items = []
    for t in TASKS:
        d = pd.read_parquet(hf_hub_download("lukaemon/bbh", f"{t}/test-00000-of-00001.parquet", repo_type="dataset"))
        idx = list(range(len(d))); random.Random(1234).shuffle(idx); h = len(idx) // 2
        for i in idx[h:][:N_PER]: items.append((f"{t}:{i}", t, d.iloc[i]["input"], R.canon_gold(t, d.iloc[i]["target"])))
    return items

def run_code(text, prefix="", timeout=10):
    m = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    code = m[0] if m else text
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(prefix + "\n" + code); path = f.name
    try: out = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception: out = ""
    try: os.unlink(path)
    except Exception: pass
    return out

class G:
    def __init__(self):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        if not FAKE:
            from vllm import LLM
            self.llm = LLM(MODEL, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=4096, seed=SEED)
    def chat(self, msgs):
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    def __call__(self, prompts, n, temp, max_new):
        if FAKE:
            t = DEMO_H if max_new == 512 else "Step... So the answer is (A)."
            return [[t] * n for _ in prompts], [[10] * n for _ in prompts]
        from vllm import SamplingParams
        outs = self.llm.generate(prompts, SamplingParams(n=n, temperature=temp, max_tokens=max_new, seed=SEED))
        return [[c.text for c in o.outputs] for o in outs], [[len(c.token_ids) for c in o.outputs] for o in outs]

def msgs(arm, q, t):
    ins = R.pal_instr(t)
    if arm == "P": return [{"role": "user", "content": q + "\n\n" + ins}]
    di = R.pal_instr("x")   # demo uses the option-text instruction
    if arm == "D": return [{"role": "user", "content": DEMO_Q + "\n\n" + di}, {"role": "assistant", "content": DEMO_D},
                           {"role": "user", "content": q + "\n\n" + ins}]
    return [{"role": "user", "content": DEMO_Q + "\n\n" + di + HDOC}, {"role": "assistant", "content": DEMO_H},
            {"role": "user", "content": q + "\n\n" + ins + HDOC}]

def go(out, g):
    os.makedirs(out, exist_ok=True); t0 = time.time(); items = load_items(); summ = {}
    cp = [g.chat([{"role": "user", "content": q + "\n\n" + R.cot_instr(t)}]) for _, t, q, _ in items]
    og, ng = g(cp, 1, 0.0, 1024)
    with gzip.open(os.path.join(out, "C.jsonl.gz"), "wt") as f:
        for (uid, t, q, gold), o, n in zip(items, og, ng):
            f.write(json.dumps(dict(uid=uid, task=t, gold=gold, ans=R.parse_ans(o[0], t, q), ntok=n[0], tail=o[0][-300:])) + "\n")
    print(f"C done {time.time()-t0:.0f}s", flush=True)
    for arm in ("H", "P", "D"):   # deciding arm first
        pre = HELPER if arm == "H" else ""
        pp = [g.chat(msgs(arm, q, t)) for _, t, q, _ in items]
        for tag, n_, temp in ((("g", 1, 0.0), ("s", 4, 0.8)) if arm != "D" else (("g", 1, 0.0),)):
            po, pn = g(pp, n_, temp, 512)
            flat = [x for o in po for x in o]
            with ThreadPoolExecutor(16) as ex: runs = list(ex.map(lambda x: run_code(x, pre, 10 if tag == "g" else 5), flat))
            with gzip.open(os.path.join(out, f"{arm}{tag}.jsonl.gz"), "wt") as f:
                for k, ((uid, t, q, gold), o, n) in enumerate(zip(items, po, pn)):
                    rr = runs[k * n_:(k + 1) * n_]
                    f.write(json.dumps(dict(uid=uid, task=t, gold=gold, pal=[R.parse_pal(q, r, t) for r in rr], ntok=n,
                                            out=[r[-120:] for r in rr], text=o[0][-1500:] if tag == "g" else None)) + "\n")
            print(f"{arm}{tag} done {time.time()-t0:.0f}s", flush=True)
    # summary
    for fn in ("C", "Hg", "Pg", "Dg"):
        rows = [json.loads(l) for l in gzip.open(os.path.join(out, fn + ".jsonl.gz"), "rt")]
        for t in TASKS:
            rs = [r for r in rows if r["task"] == t]
            a = [r["ans"] if fn == "C" else r["pal"][0] for r in rs]
            summ[f"{fn}:{t}"] = (round(100 * sum(x == r["gold"] for x, r in zip(a, rs)) / len(rs), 1),
                                 round(100 * sum(x is None for x in a) / len(rs), 1))
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)
    for k, v in summ.items(): print("SUM", k, v, flush=True)
    return summ

N_PER = 125
def main():
    global N_PER
    rc = 0
    try:
        if not FAKE:
            try: import vllm
            except ImportError: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], timeout=1200, check=True)
        g = G()
        N_PER = 2; s = go("/tmp/sp_smoke", g)
        unp = sum(v[1] for k, v in s.items() if k.startswith("C:")) / len(TASKS)
        print(f"SMOKE ok (C unparsed {unp:.0f}%)", flush=True)
        if unp > 60 and not FAKE: print("ABORT: smoke CoT unparsed > 60%"); rc = 2
        elif not os.environ.get("SMOKE_ONLY"):
            N_PER = 125; go(os.path.join(HERE, "out") if not FAKE else "/tmp/sp_fake", g)
    except BaseException:
        import traceback; traceback.print_exc(); rc = 1
    print("DONE", rc); sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)

if __name__ == "__main__":
    main()
