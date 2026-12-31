"""bbh-q3base (#113): does my BBH recipe's starting point change on a 2025 base? Qwen3-1.7B (non-thinking) CoT greedy and
PAL greedy, and Qwen3-4B (non-thinking) CoT greedy + PAL greedy, on the 22-task BBH held halves of bbh-router / bbh-m5settle
(2662 items; Qwen2.5-3B CoT greedy S3G = 59.8 macro there, bbh-router-3b). Prompts/parsers/split = run.py (bbh-router copy).
Modal L4 (bf16). Each model runs in its own process group (vLLM EngineCore orphans, rg-recipe #102); outputs saved per arm.
FAKE=1: CPU logic test with canned outputs."""
import gzip, json, os, re, signal, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run as R
FAKE = bool(os.environ.get("FAKE"))
MODELS = {"q17": "Qwen/Qwen3-1.7B", "q4": "Qwen/Qwen3-4B"}
OUT = os.path.join(HERE, "out")

def run_repl(text, timeout=10):
    """join all python blocks; if the last top-level statement is a bare expression, print it (REPL style, playbook)."""
    m = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    code = "\n".join(m) if m else text
    try:
        import ast
        tree = ast.parse(code)
        if tree.body and isinstance(tree.body[-1], ast.Expr) and not (isinstance(tree.body[-1].value, ast.Call)
                and getattr(tree.body[-1].value.func, "id", "") == "print"):
            last = tree.body[-1]; seg = ast.get_source_segment(code, last)
            lines = code.splitlines(); code = "\n".join(lines[:last.lineno - 1]) + f"\nprint({seg})\n"
    except Exception:
        pass
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code); path = f.name
    try: out = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception: out = ""
    try: os.unlink(path)
    except Exception: pass
    return out[-2000:]

class G:
    def __init__(self, model):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model)
        if not FAKE:
            from vllm import LLM
            self.llm = LLM(model, dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=2048, seed=11311)
    def chat(self, q, instr):
        return self.tok.apply_chat_template([{"role": "user", "content": q + "\n\n" + instr}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
    def __call__(self, prompts, max_new):
        if FAKE:
            t = "```python\nx = 'Yes'\nx\n```" if max_new == 512 else "Step... So the answer is (A)."
            return [t for _ in prompts], [10 for _ in prompts]
        from vllm import SamplingParams
        outs = self.llm.generate(prompts, SamplingParams(n=1, temperature=0.0, max_tokens=max_new, seed=11311))
        return [o.outputs[0].text for o in outs], [len(o.outputs[0].token_ids) for o in outs]

def go(key, g, n_per, out, arms):
    os.makedirs(out, exist_ok=True)
    items = [it for it in R.load_items(n_per) if it[2] == "held"]
    for arm in arms:
        t0 = time.time()
        if arm == "C":
            texts, nt = g([g.chat(q, R.cot_instr(t)) for _, t, _, q, _ in items], 1024)
            ans = [R.parse_ans(x, t, q) for x, (_, t, _, q, _) in zip(texts, items)]; ans2 = ans
        else:
            texts, nt = g([g.chat(q, R.pal_instr(t)) for _, t, _, q, _ in items], 512)
            with ThreadPoolExecutor(8) as ex:
                o1 = list(ex.map(R.run_code, texts)); o2 = list(ex.map(run_repl, texts))
            ans = [R.parse_pal(q, o, t) for o, (_, t, _, q, _) in zip(o1, items)]    # first-block runner (old arms)
            ans2 = [R.parse_pal(q, o, t) for o, (_, t, _, q, _) in zip(o2, items)]   # REPL runner (primary for PAL)
        path = os.path.join(out, f"eval_{key}{arm}.jsonl.gz")
        with gzip.open(path, "wt") as f:
            for (uid, t, s, q, gold), x, n, a1, a2 in zip(items, texts, nt, ans, ans2):
                f.write(json.dumps(dict(uid=uid, task=t, gold=gold, ans=a2, ans_first=a1, ntok=n, text=x[-1500:])) + "\n")
        acc = sum(a == it[4] for a, it in zip(ans2, items)) / len(items); unp = sum(a is None for a in ans2) / len(items)
        cap = sum(n >= (1024 if arm == "C" else 512) for n in nt)
        print(f"arm {key}{arm} n={len(items)} micro {acc:.3f} unparsed {unp:.3f} cap {cap} mean_tok {sum(nt)/len(nt):.0f} "
              f"{time.time()-t0:.0f}s", flush=True)
        for x in texts[:2]: print("TAIL", key, arm, repr(x[-150:]), flush=True)
        if unp > 0.6 and n_per <= 2 and not FAKE: raise SystemExit(f"smoke unparsed {unp:.2f} > 0.6 for {key}{arm}")

def one(key):
    rc = 0
    try:
        g = G(MODELS[key])
        go(key, g, 2, "/tmp/q3b_smoke", ["C", "P"])          # in-job smoke: same model + settings, 2 items/task
        print("SMOKE ok", key, flush=True)
        go(key, g, 125, OUT if not FAKE else "/tmp/q3b_fake", ["C", "P"])
    except BaseException:
        import traceback; traceback.print_exc(); rc = 1
    sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)

def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--one": return one(sys.argv[2])
    if not FAKE:
        try: import vllm  # noqa
        except ImportError: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], timeout=1200, check=True)
        os.system(f"{sys.executable} -m pip list 2>/dev/null | grep -iE '^(torch|vllm|transformers) '")
    for key in ("q17", "q4"):
        p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--one", key], start_new_session=True)
        try: rc = p.wait(timeout=55 * 60)
        except subprocess.TimeoutExpired: rc = "timeout"
        try: os.killpg(p.pid, signal.SIGKILL)
        except Exception: pass
        print("PHASE", key, "rc", rc, flush=True)
    print("DONE", flush=True)

if __name__ == "__main__":
    main()
