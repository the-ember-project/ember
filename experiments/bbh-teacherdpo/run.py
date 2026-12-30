"""bbh-teacherdpo (#112): own-vote vs Qwen3-1.7B-vote labels for Qwen2.5-1.5B CoT DPO on the 7 BBH gap tasks, matched
pair count, 3 seeds/arm. See README. Library: bbhlib.py (= bbh-m5settle/run.py). Driver: `python run.py` (Kaggle 2xT4).
Each phase runs in its own process group with a timeout and a hard exit."""
import argparse, gzip, json, os, random, signal, subprocess, sys, threading, time
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
GAP = ["date_understanding", "temporal_sequences", "logical_deduction_five_objects", "logical_deduction_seven_objects",
       "disambiguation_qa", "salient_translation_error_detection", "snarks"]
os.environ["TASKS_OVERRIDE"] = os.environ.get("TASKS_OVERRIDE") or ",".join(GAP)
os.environ.setdefault("PYTHONHASHSEED", "0")
sys.path.insert(0, HERE)
import bbhlib as B
POLICY, TEACHER = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen3-1.7B"
MAXP = int(os.environ.get("MAXP_T", "960"))   # env override for CPU tests only

def vote(ans):   # plurality; ties -> earliest; None never wins
    c, first = Counter(), {}
    for i, x in enumerate(ans):
        if x is None: continue
        c[x] += 1; first.setdefault(x, i)
    return max(c, key=lambda x: (c[x], -first[x])) if c else None

def phase_gen(a):
    items = [x for x in B.load_items(a.n_per) if x[2] in ("train", "probe")]
    name = TEACHER if a.who == "tch" else POLICY
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    kw = {"enable_thinking": False} if a.who == "tch" else {}
    prompts = [tok.apply_chat_template([{"role": "user", "content": q + "\n\n" + B.cot_instr(t)}], tokenize=False,
                                       add_generation_prompt=True, **kw) for _, t, _, q, _ in items]
    print("PROMPT0", a.who, repr(prompts[0][-200:]), flush=True)
    from vllm import LLM, SamplingParams
    llm = LLM(name, dtype="half", gpu_memory_utilization=0.90 if a.who == "tch" else 0.85, max_model_len=2048, seed=a.seed)
    k = a.k_tch if a.who == "tch" else a.k_own
    path = os.path.join(a.work, f"gen_{a.who}.jsonl"); t0 = time.time(); n_un = n_all = n_cap = 0
    if os.path.exists(path): os.remove(path)
    for task in dict.fromkeys(t for _, t, _, _, _ in items):   # per task, appended (bbh-xpanel run 1 lost everything)
        idx = [i for i, x in enumerate(items) if x[1] == task]
        outs = llm.generate([prompts[i] for i in idx], SamplingParams(n=k, temperature=0.8, top_p=1.0, max_tokens=a.max_new, seed=a.seed))
        with open(path, "a") as f:
            for i, o in zip(idx, outs):
                uid, t, s, q, gold = items[i]
                texts = [c.text for c in o.outputs]; nt = [len(c.token_ids) for c in o.outputs]
                ans = [B.parse_ans(x, t, q) for x in texts]
                n_un += sum(x is None for x in ans); n_all += len(ans); n_cap += sum(n >= a.max_new for n in nt)
                f.write(json.dumps(dict(uid=uid, task=t, q=q, gold=gold, texts=texts if a.who == "own" else [], ntok=nt, ans=ans)) + "\n")
        print(f"gen {a.who} task {task} {len(idx)} items {time.time()-t0:.0f}s unparsed {n_un}/{n_all} cap {n_cap}", flush=True)
    with open(path) as f, gzip.open(os.path.join(a.out, f"gen_{a.who}_answers.jsonl.gz"), "wt") as g:
        for line in f:
            r = json.loads(line); g.write(json.dumps({k_: r[k_] for k_ in ("uid", "task", "gold", "ans", "ntok")}) + "\n")
    print(f"gen {a.who} done {len(items)} items {time.time()-t0:.0f}s unparsed {n_un}/{n_all} cap {n_cap}", flush=True)

def load_rows(work):
    own = {r["uid"]: r for r in map(json.loads, open(os.path.join(work, "gen_own.jsonl")))}
    tch = {r["uid"]: r for r in map(json.loads, open(os.path.join(work, "gen_tch.jsonl")))}
    return own, tch

def pairs_for(own, tch, arm, seed):
    P = []; st = Counter()
    rng = random.Random(seed)
    for uid in sorted(own):
        r = own[uid]
        lab = vote(r["ans"]) if arm == "OWN" else (vote(tch[uid]["ans"]) if uid in tch else None)
        if lab is None: continue
        ch = list(dict.fromkeys(t for t, x in zip(r["texts"], r["ans"]) if x == lab))
        rj = list(dict.fromkeys(t for t, x in zip(r["texts"], r["ans"]) if x is not None and x != lab))
        if not ch or not rj: continue
        rng.shuffle(ch); rng.shuffle(rj)
        for c, j in list(zip(ch, rj))[:4]:
            P.append((r["q"], c, j, r["task"], lab == r["gold"]))
    return P

def build_matched(work, arm, seed, smoke=False):
    own, tch = load_rows(work)
    PO, PT = pairs_for(own, tch, "OWN", seed), pairs_for(own, tch, "TCH", seed)
    N = min(len(PO), len(PT), MAXP)
    if smoke and N == 0: N = max(1, min(8, max(len(PO), len(PT))))
    P = PO if arm == "OWN" else PT
    rng = random.Random(seed + 1); rng.shuffle(P); P = P[:N]
    st = dict(arm=arm, own_pairs_avail=len(PO), tch_pairs_avail=len(PT), N=len(P),
              chosen_correct=sum(p[4] for p in P) / max(1, len(P)),
              len_chosen=sum(len(p[1]) for p in P) / max(1, len(P)), len_rejected=sum(len(p[2]) for p in P) / max(1, len(P)),
              per_task=dict(Counter(p[3] for p in P)))
    return [(q, c, j, t) for q, c, j, t, _ in P], st

def phase_train(a):
    data, st = build_matched(a.work, a.arm, a.train_seed, a.smoke)
    print("pairs", json.dumps(st), flush=True)
    json.dump(st, open(os.path.join(a.out, f"pairs_{a.name}.json"), "w"), indent=1)
    B.pal_instr = lambda t, p=None: B.cot_instr(t)   # train in CoT format (bbhlib's enc uses pal_instr)
    B.build_pairs = lambda rows, seed, tasks="all": (data, dict(st))
    json.dump([], open(os.path.join(a.work, "gen.json"), "w"))   # phase_train loads it; rows unused by the patched build_pairs
    B.phase_train(a)

def phase_eval(a):
    items = [it for it in B.load_items(a.n_per) if it[2] == "held"]
    arms = [x for x in a.eval_arms.split(",") if x == "BASE" or os.path.exists(os.path.join(a.work, f"lora_{x}"))]
    print("eval arms", arms, "items", len(items), flush=True)
    g = B.Gen(a, lora=True)
    prompts = [g.chat(q, B.cot_instr(t)) for _, t, _, q, _ in items]
    for j, arm in enumerate(arms):
        t0 = time.time()
        g.set_lora(None if arm == "BASE" else os.path.join(a.work, f"lora_{arm}"))
        outs, nt = g(prompts, 1, 0.0, lora_id=j + 1)
        ans = [B.parse_ans(o[0], it[1], it[3]) for it, o in zip(items, outs)]
        with gzip.open(os.path.join(a.out, f"eval_{arm}.jsonl.gz"), "wt") as f:
            for (uid, t, s, q, gold), o, n, x in zip(items, outs, nt, ans):
                f.write(json.dumps(dict(uid=uid, task=t, gold=gold, ans=x, ntok=n[0], text=o[0][-400:])) + "\n")
        acc = sum(x == it[4] for it, x in zip(items, ans)) / max(1, len(items))
        print(f"eval {arm}: held CoT greedy {acc:.4f} unparsed {sum(x is None for x in ans)}/{len(ans)} {time.time()-t0:.0f}s", flush=True)

def run_phase(argv, tmo, gpu="0"):
    e = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), MASTER_PORT=str(29500 + int(gpu)))
    p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--one"] + argv, start_new_session=True, env=e)
    return p, tmo, argv
def finish(h, T0):
    p, tmo, argv = h
    try: rc = p.wait(timeout=tmo)
    except subprocess.TimeoutExpired: rc = "timeout"
    try: os.killpg(p.pid, signal.SIGKILL)   # kill leftovers (vLLM EngineCore orphans, rg-recipe #102)
    except Exception: pass
    print("PHASE", " ".join(x for x in argv if not x.startswith("/")), "rc", rc, f"(total {(time.time()-T0)/60:.0f} min)", flush=True); return rc

def flow(a, sm, T0):
    w = a.work + ("_smoke" if sm else ""); out = (a.work + "_smoke_out") if sm else a.out
    os.makedirs(w, exist_ok=True); os.makedirs(out, exist_ok=True)
    C = ["--work", w, "--out", out, "--n_per", "3" if sm else str(a.n_per)] + (["--smoke", "--epochs", "1"] if sm else [])
    left = lambda: a.job_min * 60 - (time.time() - T0)
    tmo = lambda cap: 1200 if sm else max(300, min(cap, left() - 120))
    # generation: own on GPU0, teacher on GPU1, in parallel; one retry each (not after a timeout)
    def gen(who, gpu, res):
        rc = finish(run_phase(["--phase", "gen", "--who", who, "--seed", "11211" if who == "own" else "11212"] + C, tmo(3600), gpu), T0)
        if rc not in (0, "timeout"): rc = finish(run_phase(["--phase", "gen", "--who", who, "--seed", "11211" if who == "own" else "11212"] + C, tmo(3600), gpu), T0)
        res[who] = rc
    res = {}; th = threading.Thread(target=gen, args=("tch", "1", res)); th.start(); gen("own", "0", res); th.join()
    if res.get("own") != 0 or res.get("tch") != 0: print("GEN FAILED", res, flush=True); return 1
    lanes = {"0": [("OWN1", "OWN", 11221), ("TCH2", "TCH", 11222), ("OWN3", "OWN", 11223)],
             "1": [("TCH1", "TCH", 11221), ("OWN2", "OWN", 11222), ("TCH3", "TCH", 11223)]}
    if sm: lanes = {"0": lanes["0"][:1], "1": lanes["1"][:1]}
    rcs = []
    def lane(gpu):
        for i, (nm, arm, ts) in enumerate(lanes[gpu]):
            if not sm and i == 2 and left() < 50 * 60: print("SKIP (time guard)", nm, flush=True); continue
            rcs.append(finish(run_phase(["--phase", "train", "--name", nm, "--arm", arm, "--train_seed", str(ts)] + C, tmo(2400), gpu), T0))
    th = threading.Thread(target=lane, args=("1",)); th.start(); lane("0"); th.join()
    if sm and any(r != 0 for r in rcs): return 1
    ev = {"0": "BASE,OWN1,TCH2,OWN3", "1": "TCH1,OWN2,TCH3"}
    if sm: ev = {"0": "BASE,OWN1", "1": "TCH1"}
    erc = []
    def evl(gpu): erc.append(finish(run_phase(["--phase", "eval", "--eval_arms", ev[gpu], "--max_new", "1024", "--backend", "vllm"] + C, tmo(2400), gpu), T0))
    th = threading.Thread(target=evl, args=("1",)); th.start(); evl("0"); th.join()
    return 1 if (sm and any(r != 0 for r in erc)) else 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", action="store_true"); ap.add_argument("--phase"); ap.add_argument("--who", default="own")
    ap.add_argument("--arm", default="OWN"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--k_own", type=int, default=8); ap.add_argument("--k_tch", type=int, default=2)
    ap.add_argument("--job_min", type=int, default=int(os.environ.get("JOB_MIN", "170")))
    # fields used by bbhlib.phase_train / Gen (defaults = bbh-m5settle recipe)
    ap.add_argument("--backend", default="vllm"); ap.add_argument("--model", default=POLICY); ap.add_argument("--n_per", type=int, default=125)
    ap.add_argument("--max_new", type=int, default=1024); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--seed", type=int, default=11211)
    ap.add_argument("--beta", type=float, default=0.1); ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--mb", type=int, default=1)
    ap.add_argument("--max_len", type=int, default=1400); ap.add_argument("--train_seed", type=int, default=11221); ap.add_argument("--name", default="X")
    ap.add_argument("--train_tasks", default="all"); ap.add_argument("--eval_arms", default="BASE")
    ap.add_argument("--work", default="/tmp/tdpo"); ap.add_argument("--out", default=HERE)
    a = ap.parse_args(); os.makedirs(a.work, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    if a.one:
        rc = 0
        try: {"gen": phase_gen, "train": phase_train, "eval": phase_eval}[a.phase](a)
        except BaseException:
            import traceback; traceback.print_exc(); rc = 1
        sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)
    T0 = time.time()
    try:
        import vllm, peft  # noqa
    except ImportError:
        try: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "peft"], timeout=1500, check=True)
        except Exception as e: print("pip failed:", repr(e)[:300], flush=True)
    try: import cutlass  # noqa  (vLLM 0.34+ warmup imports cutlass, missing on Kaggle)
    except Exception: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nvidia-cutlass-dsl"], timeout=600, check=False)
    os.system(f"{sys.executable} -m pip list 2>/dev/null | grep -iE '^(torch|vllm|transformers|peft) '")
    if flow(a, True, T0) != 0: print("SMOKE FAILED; stopping before the full run", flush=True); sys.stdout.flush(); os._exit(1)
    print(f"SMOKE OK ({(time.time()-T0)/60:.0f} min)", flush=True)
    if os.environ.get("SMOKE_ONLY"): sys.stdout.flush(); os._exit(0)
    flow(a, False, T0); print("DONE", flush=True); sys.stdout.flush(); os._exit(0)

if __name__ == "__main__":
    main()
