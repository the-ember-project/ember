"""bbh-autofmt2 (#85, confirmatory): copy of bbh-autofmt/train.py with two new pair-building rules (see README).
  R = agreement-routed labels: per task pick the format (code vs text) whose samples agree more with each other; label = that
      format's plurality (>=3 parsed, share >=.5); chosen from that format; rejected = any PARSED sample with another answer.
  F = PLUR14 (bbh-autofmt's D rule) but rejected restricted to PARSED answers (D put crashed programs in the rejected pool).
Original docstring follows.
bbh-autofmt training (#84, confirmatory): label-free DPO that teaches BASE Qwen2.5-1.5B to pick its own format (program vs text)
under ONE prompt (AUTO-A, pilot.py), on the train halves of all 22 bbh-hybrid tasks; evaluated by AUTO-A greedy (1 generation) on held halves.
Arms (2 seeds each):  D = hybrid distillation: label = plurality of 14 own samples (6 AUTO-A + 4 CoT-prompt + 4 PAL-prompt, T=0.8),
  chosen/rejected drawn from all 14 texts, trained under the AUTO-A prompt.  S = own-vote sharpening: label = plurality of the 6 AUTO-A
  samples only; chosen/rejected from those 6.  Same pair cap (880), epochs (2), lr, beta, LoRA as bbh-gated2/hybrid (run.py phase_train)."""
import argparse, glob, gzip, json, os, random, re, subprocess, sys, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run as R
import pilot as P

def label(ans, minv):
    c = Counter(x for x in ans if x).most_common(2)
    if not c or c[0][1] < minv or (minv > 1 and len(c) > 1 and c[1][1] == c[0][1]): return None   # minv 1 = smoke only
    return c[0][0]

def phase_gen(a):
    items = [x for x in R.load_items(a.n_per) if x[2] == "train"][a.shard::a.nshard]
    g = R.Gen(a); t0 = time.time()
    pa = [g.chat(q, P.auto_instr(t, True)) for _, t, _, q, _ in items]
    pc = [g.chat(q, R.cot_instr(t)) for _, t, _, q, _ in items]
    pp = [g.chat(q, R.pal_instr(t)) for _, t, _, q, _ in items]
    oa, na = g(pa, a.k_auto, 0.8); oc, nc = g(pc, a.k_cot, 0.8); op, np_ = g(pp, a.k_pal, 0.8)
    print(f"gen done {time.time()-t0:.0f}s", flush=True)
    flat = [x for o in op for x in o]
    with ThreadPoolExecutor(16) as ex: runs = list(ex.map(lambda x: R.run_code(x, timeout=5), flat))
    rows = []
    for j, (uid, t, s, q, gold) in enumerate(items):
        try: aa, fa = P.score(oa[j], t, q)
        except Exception: aa, fa = [None] * len(oa[j]), ["?"] * len(oa[j])
        ca = [R.parse_ans(x, t, q) for x in oc[j]]
        pr = runs[j * a.k_pal:(j + 1) * a.k_pal]; pa_ = []
        for r in pr:
            try: pa_.append(R.parse_pal(q, r, t))
            except Exception: pa_.append(None)
        rows.append(dict(uid=uid, task=t, q=q, gold=gold, at=oa[j], aa=aa, fa=fa, ct=oc[j], ca=ca, pt=op[j], pa=pa_,
                         ntok=dict(a=na[j], c=nc[j], p=np_[j])))
    json.dump(rows, open(os.path.join(a.work, f"gen.s{a.shard}.json"), "w"))
    with gzip.open(os.path.join(a.out, f"gen.s{a.shard}.jsonl.gz"), "wt") as f:
        for r in rows: f.write(json.dumps({k: r[k] for k in ("uid", "task", "gold", "aa", "fa", "ca", "pa", "ntok")}) + "\n")
    print(f"gen phase done {time.time()-t0:.0f}s", flush=True)

MINF = [3]   # min parsed answers in a format (smoke: 1)

def fmt_split(r):
    """(code_texts, code_ans), (text_texts, text_ans): AUTO samples by their own format, PAL-prompt = code, CoT-prompt = text."""
    ct_, ca_, tt_, ta_ = [], [], [], []
    for t, x, f in zip(r["at"], r["aa"], r["fa"]):
        (ct_ if f == "P" else tt_).append(t); (ca_ if f == "P" else ta_).append(x)
    return (ct_ + r["pt"], ca_ + r["pa"]), (tt_ + r["ct"], ta_ + r["ca"])

def top_share(ans):
    xs = [x for x in ans if x]
    c = Counter(xs).most_common(2)
    if len(xs) < MINF[0] or not c or (len(c) > 1 and c[0][1] == c[1][1]): return None, 0.0
    return c[0][0], c[0][1] / len(xs)

def task_pick(rows):
    """Label-free per-task format choice: higher mean within-format top-answer share (format needs >=3 parsed on >=20% of items)."""
    bt = {}
    for r in rows: bt.setdefault(r["task"], []).append(r)
    pick = {}
    for t, rs in bt.items():
        sc = {}
        for k, nm in ((0, "code"), (1, "text")):
            sh = [top_share(fmt_split(r)[k][1])[1] for r in rs if sum(1 for x in fmt_split(r)[k][1] if x) >= MINF[0]]
            sc[nm] = sum(sh) / len(sh) if len(sh) >= 0.2 * len(rs) else -1
        pick[t] = max(sc, key=sc.get)
    return pick

def build(rows, arm, seed, a):
    rng = random.Random(seed); out = []; st = Counter()
    MINF[0] = a.min_fmt; pick = task_pick(rows) if arm == "R" else {}
    for t, v in pick.items(): st[f"pick_{t}"] = v
    for r in rows:
        texts, ans = r["at"] + r["ct"] + r["pt"], r["aa"] + r["ca"] + r["pa"]
        if arm == "R":
            k = 0 if pick[r["task"]] == "code" else 1
            ft, fa_ = fmt_split(r)[k]
            lab, sh = top_share(fa_)
            if lab is None or sh < 0.5: continue
            ch = [t for t, x in zip(ft, fa_) if x == lab]
        else:   # F
            lab = label(ans, a.minv_d)
            if lab is None: continue
            ch = [t for t, x in zip(texts, ans) if x == lab]
        rj = [t for t, x in zip(texts, ans) if x and x != lab]
        if not ch or not rj: continue
        out.append((r["q"], rng.choice(ch), rng.choice(rj), r["task"], lab == r["gold"]))
    rng.shuffle(out); out = out[:a.cap]
    for q, c, j, t, ok in out:
        st[f"{t}_pairs"] += 1; st[f"{t}_label_correct"] += ok; st[f"{t}_chosen_code"] += P.is_code(c); st[f"{t}_rejected_code"] += P.is_code(j)
    st["label_prec"] = round(sum(x[4] for x in out) / max(1, len(out)), 4)
    st["chosen_code"] = round(sum(P.is_code(x[1]) for x in out) / max(1, len(out)), 4)
    return [x[:4] for x in out], dict(st)

def phase_train(a):
    rows = [r for f in sorted(glob.glob(os.path.join(a.work, "gen.s*.json"))) for r in json.load(open(f))]
    AI = {t: P.auto_instr(t, True) for t in R.TASKS}
    arm = a.name[0]
    pairs, st = build(rows, arm, a.train_seed, a)
    json.dump(rows, open(os.path.join(a.work, "gen.json"), "w"))   # R.phase_train loads it; our build ignores its arg
    R.build_pairs = lambda rows_, seed, tasks: (pairs, st)
    R.pal_instr = lambda t, p=None: AI[t]   # train under the AUTO-A prompt
    R.phase_train(a)

def phase_eval(a):
    items = [it for it in R.load_items(a.n_per) if it[2] == "held"]
    arms = [x for x in a.eval_arms.split(",") if x == "BASE" or os.path.exists(os.path.join(a.work, f"lora_{x}"))]
    g = R.Gen(a, lora=True)
    for j, arm in enumerate(arms):
        t0 = time.time(); base = arm == "BASE"
        g.set_lora(None if base else os.path.join(a.work, f"lora_{arm}"))
        o, n = g([g.chat(q, P.auto_instr(t, True)) for _, t, _, q, _ in items], 1, 0.0, lora_id=j + 1)
        with gzip.open(os.path.join(a.out, f"eval_{arm}.jsonl.gz"), "wt") as f:
            for (uid, t, s, q, gold), oo, nn in zip(items, o, n):
                try: A, F = P.score(oo, t, q)
                except Exception: A, F = [None], ["?"]
                f.write(json.dumps(dict(uid=uid, task=t, gold=gold, ans=A[0], fmt=F[0], ntok=nn[0], text=oo[0][-400:])) + "\n")
        print(f"eval {arm} done {time.time()-t0:.0f}s", flush=True)
        if a.backend == "hf" and not base: g.set_lora(None); del g; g = R.Gen(a, lora=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all"); ap.add_argument("--backend", default="auto"); ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--n_per", type=int, default=125); ap.add_argument("--k_auto", type=int, default=6); ap.add_argument("--k_cot", type=int, default=4)
    ap.add_argument("--k_pal", type=int, default=4); ap.add_argument("--max_new", type=int, default=1024); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=8501); ap.add_argument("--beta", type=float, default=0.1); ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--mb", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=896); ap.add_argument("--train_seed", type=int, default=8411); ap.add_argument("--name", default="R1")
    ap.add_argument("--train_tasks", default="all"); ap.add_argument("--cap", type=int, default=880); ap.add_argument("--minv_d", type=int, default=8)
    ap.add_argument("--minv_s", type=int, default=4); ap.add_argument("--min_fmt", type=int, default=3); ap.add_argument("--eval_arms", default="BASE")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--out", default=HERE); ap.add_argument("--work", default="/tmp/autofmt_tr")
    a = ap.parse_args(); os.makedirs(a.work, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    if a.phase != "all":   # hard-exit either way (vLLM shutdown hangs, m3-stack run 1)
        rc = 0
        try: {"gen": phase_gen, "train": phase_train, "eval": phase_eval}[a.phase](a)
        except BaseException:
            import traceback; traceback.print_exc(); rc = 1
        sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)
    T0 = time.time(); LIMIT = float(os.environ.get("JOB_MIN", "165")) * 60
    if a.backend == "auto":
        a.backend = "hf"
        try:
            try: import vllm, peft
            except ImportError: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "peft"], timeout=1200, check=True)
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

    def flow(sm):
        w = a.work + ("_smoke" if sm else ""); out = (a.work + "_smoke_out") if sm else a.out; os.makedirs(out, exist_ok=True)
        C = ["--work", w, "--out", out, "--n_per", "1" if sm else str(a.n_per)]
        if sm: C += ["--max_new", "256", "--max_len", "600", "--k_auto", "2", "--k_cot", "2", "--k_pal", "2", "--minv_d", "1", "--minv_s", "1", "--min_fmt", "1"]
        G = [0, 1] if ngpu >= 2 else [0, 0]
        def start(ph, ex, gpu):
            e = dict(os.environ); e["MASTER_PORT"] = str(29500 + gpu)
            if ngpu: e["CUDA_VISIBLE_DEVICES"] = str(gpu)
            return subprocess.Popen(me + ["--phase", ph] + C + ex, env=e)
        def finish(p, tag):
            try: rc = p.wait(timeout=1500 if sm else max(600, LIMIT - (time.time() - T0)))
            except subprocess.TimeoutExpired: p.kill(); rc = -9
            print(f"{'SMOKE ' if sm else ''}PHASE {tag} rc={rc} (total {(time.time()-T0)/60:.0f} min)", flush=True); return rc
        def pair(jobs):   # run two jobs in parallel when 2 GPUs, else in turn
            if ngpu >= 2:
                ps = [(start(*j[:3]), j[3]) for j in jobs]; return [finish(p, t) for p, t in ps]
            return [finish(start(*j[:3]), j[3]) for j in jobs]
        nsh = 2
        rcs = pair([("gen", ["--shard", str(i), "--nshard", str(nsh), "--seed", str(a.seed + i)], G[i], f"gen s{i}") for i in range(nsh)])
        for i, rc in enumerate(rcs):
            if rc != 0: rcs[i] = finish(start("gen", ["--shard", str(i), "--nshard", str(nsh), "--seed", str(a.seed + i)], G[i]), f"gen s{i} retry")
        if max(rcs) != 0: return 1
        tr = lambda nm, ts, gpu: ("train", ["--name", nm, "--train_seed", str(ts)], gpu, f"train {nm}")
        pair([tr("R1", 8511, G[0]), tr("R2", 8512, G[1])])   # deciding arm first
        F_ok = sm or (LIMIT - (time.time() - T0)) > 50 * 60
        if F_ok: pair([tr("F1", 8521, G[0]), tr("F2", 8522, G[1])])
        else: print("time guard: skipping F arm", flush=True)
        pair([("eval", ["--eval_arms", "BASE,R1,F1", "--seed", str(a.seed + 10)], G[0], "eval BASE,R1,F1"),
              ("eval", ["--eval_arms", "R2,F2", "--seed", str(a.seed + 11)], G[1], "eval R2,F2")])
        return 0

    if flow(True) != 0: print("smoke failed; stopping before the full run"); sys.stdout.flush(); os._exit(1)
    if os.environ.get("SMOKE_ONLY"): print("SMOKE_ONLY done"); sys.stdout.flush(); os._exit(0)
    flow(False); print("DONE"); sys.stdout.flush(); os._exit(0)

if __name__ == "__main__":
    main()
