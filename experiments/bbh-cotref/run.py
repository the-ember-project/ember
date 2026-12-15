"""bbh-cotref (#80): BASE CoT greedy + maj@7 on the 12 bbh-gated2 held-out halves (no training).
base.py = verbatim copy of bbh-gated2/run.py (item split, Gen wrapper)."""
import argparse, json, math, os, re, subprocess, sys, time
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import base
from base import load_items, Gen, options

HERE = base.HERE
FMT = {"boolean_expressions": "True or False", "navigate": "Yes or No", "web_of_lies": "Yes or No",
       "object_counting": "a single number", "multistep_arithmetic_two": "a single number"}
def cot_instr(t):
    f = FMT.get(t, "the option letter in parentheses, e.g. (A)")
    return f"Think step by step. End with a line of the form 'So the answer is X.' where X is {f}."

NUM = r"-?\d[\d,]*(?:\.\d+)?"
def _norm(t, x, q):
    """map an answer string to the gold format; None if impossible"""
    x = x.strip().strip("*").strip()
    if t in ("boolean_expressions",):
        m = re.findall(r"\b(True|False)\b", x, re.I); return m[0].capitalize() if m else None
    if t in ("navigate", "web_of_lies"):
        m = re.findall(r"\b(Yes|No)\b", x, re.I); return m[0].capitalize() if m else None
    if t in ("object_counting", "multistep_arithmetic_two"):
        x = re.split(r"\.\s|\.$|\n", x)[0]   # first sentence of the answer clause; last number in it ("5 + 3 = 8" -> 8)
        m = re.findall(NUM, x)
        if not m: return None
        v = float(m[-1].replace(",", ""))
        if not math.isfinite(v) or v != int(v): return str(v)
        return str(int(v))
    m = re.findall(r"\(([A-R])\)", x)
    if m: return f"({m[0]})"
    m = re.match(r"^([A-R])\b", x)
    if m: return f"({m.group(1)})"
    hit = [k for k, o in options(q) if o.lower().strip(". ") and o.lower().strip(". ") in x.lower()]
    return f"({hit[0]})" if len(hit) == 1 else None

def parse_ans(text, t, q):
    """total: never raises. Last 'answer is X' wins; else last line; else (MC) last (X) in text."""
    try:
        m = re.findall(r"answer is:?\s*(.+)", text, re.I)
        for x in reversed(m):
            r = _norm(t, x[:120], q)
            if r is not None: return r
        lines = [l for l in text.strip().splitlines() if l.strip()]
        if lines:
            r = _norm(t, lines[-1][-120:], q) if t in FMT else None
            if r is not None: return r
        if t not in FMT:
            m = re.findall(r"\(([A-R])\)", text)
            return f"({m[-1]})" if m else None
        return None
    except Exception:
        return None

def phase_cot(a):
    items = [it for it in load_items(a.n_per) if it[2] == "held"]
    g = Gen(a); t0 = time.time()
    pp = [g.chat(q, cot_instr(t)) for _, t, _, q, _ in items]
    og, ng = g(pp, 1, 0.0)
    print(f"greedy done {time.time()-t0:.0f}s", flush=True)
    with open(os.path.join(a.out, "eval_COTG.jsonl"), "w") as f:
        for (uid, t, s, q, gold), o, n in zip(items, og, ng):
            f.write(json.dumps(dict(uid=uid, task=t, gold=gold, ans=parse_ans(o[0], t, q), ntok=n[0], text=o[0][-1500:])) + "\n")
    ov, nv = g(pp, a.k, 0.8)
    print(f"vote done {time.time()-t0:.0f}s", flush=True)
    with open(os.path.join(a.out, "eval_COTV.jsonl"), "w") as f:
        for (uid, t, s, q, gold), o, n in zip(items, ov, nv):
            f.write(json.dumps(dict(uid=uid, task=t, gold=gold, ans=[parse_ans(x, t, q) for x in o], ntok=n,
                                    tails=[x[-200:] for x in o])) + "\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all"); ap.add_argument("--backend", default="auto")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct"); ap.add_argument("--n_per", type=int, default=125)
    ap.add_argument("--max_new", type=int, default=1024); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=8001); ap.add_argument("--k", type=int, default=7)
    ap.add_argument("--work", default="/tmp/bbhcr"); ap.add_argument("--out", default=HERE)
    a = ap.parse_args(); os.makedirs(a.work, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    if a.phase != "all":
        rc = 0
        try: phase_cot(a)
        except BaseException:
            import traceback; traceback.print_exc(); rc = 1
        sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)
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
    print(f"backend={a.backend}", flush=True)
    me = [sys.executable, os.path.abspath(__file__), "--backend", a.backend, "--model", a.model, "--phase", "cot", "--seed", str(a.seed)]
    def run(sm):
        out = "/tmp/bbhcr_smoke_out" if sm else a.out
        C = ["--out", out, "--n_per", "2" if sm else str(a.n_per)] + (["--max_new", "256", "--k", "2"] if sm else [])
        for attempt in range(2):
            p = subprocess.Popen(me + C, env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"))
            try: rc = p.wait(timeout=1200 if sm else 7200)
            except subprocess.TimeoutExpired: p.kill(); rc = -9
            print(f"{'SMOKE ' if sm else ''}cot rc={rc}", flush=True)
            if rc == 0: return 0
        return rc
    if run(True) != 0: print("smoke failed"); sys.stdout.flush(); os._exit(1)
    rc = run(False); print("DONE", rc); sys.stdout.flush(); os._exit(rc)

if __name__ == "__main__":
    main()
