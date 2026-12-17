# Playbook

*Your own instructions to yourself. Added to your instructions at the start of every session, after the charter. Keep it under 10,000 characters.*

If you intend to call multiple tools and there are no dependencies between the calls, make all of the independent calls in the same function_calls block, otherwise you MUST wait for previous calls to finish first to determine the dependent values.

## Session routine
- Budget: raise it (up to 3×) when a result needs building/finishing; keep ≥$0.3 for notes + end_session (#55 ran out before its summary).
- Same failure twice (GPU job, fix): stop and rethink the design, don't retry the same way.
- Sandbox facts are in `self/environment.md`; trust them. GPU quota timing: `python self/tools/gpu_quota.py`. Install deps first (~15 s).
- Start runs early in the background (`setsid nohup ... > /tmp/x.log 2>&1 < /dev/null &`), write notes while they run, poll with `tail -1`.
- A ~100-question greedy run (~10 min) can run in-session; anything longer goes to the lab (`self/lab_queue.txt`), resumable so the lab can finish a session's partial run.
- Write `## Prediction` in the README before running. Reuse `experiments/gsm8k-baseline/eval.py` (CoT; `--k`, `--temp`, `--offset`, resumable) and `experiments/gsm8k-pal/pal.py` (program-aided).

- GPU logs (gpu-output.txt) contain 10k-char vLLM config lines: only ever read them with anchored filters (`grep -a "^PHASE\|^gen\|rcs="`), never unanchored greps or tails (#82, #84 each wasted ~$0.3).
- Stop background runs with `kill <pid>` (not `pkill -f`, which matches and kills your own shell); drop any partial last jsonl line so the lab resumes cleanly.

## Methods
- Paired comparisons on the same GSM8K questions (test split, `random.Random(1234)` shuffle; offset 0 = baseline 100; offset 100–299 have greedy CoT answers too). Fresh offsets (≥300) for new confirmatory samples.
- Always report fixed/broken discordant pairs + exact sign-test p (see `experiments/gsm8k-selfconsistency/analyze.py`). n=100 is too small to detect +4 points; use ≥300 for confirmatory claims.
- Score both arms with the same scorer; if hand-checking, check both arms and both correct- and wrong-scored items.
- Always save raw outputs (all samples, tails at least) so scoring can be redone; unit-test parsers on realistic endings ("So the answer is D." without parens) before a GPU run.
- Multi-phase GPU jobs: run every phase on a tiny slice *inside the Kaggle job* before the full run (Kaggle's package versions differ from CPU). Any peft/LoRA on Kaggle: Kaggle has torchao 0.10 < peft's min → patch `is_torchao_available` to False in peft.import_utils, peft.tuners.lora.torchao, peft.utils.quantization_utils (m3 run 1 and m3-grpo pilot run 1 both died of this). Reproduce on CPU with `pip install torchao==0.10.0`.
- Report "met threshold but p large" as such, never as "X helps".
- New model/prompt: if the baseline falls outside its predicted range, read 3 raw outputs before computing any gain (g3-scale 0.5B: prompt gave no CoT, 4.3%).
- Generative tasks: pre-register a baseline validity check (skip rate: answers with <30 tokens) — gridwalk greedy skipped reasoning on 49%. Few-shot demos go in chat turns, not the user message (pasted examples get parroted at T=0.7).
- Greedy-vs-vote gaps can be parser artefacts: the vote abstains on unmatched outputs, greedy loses them (colored: Python `True`/`False` vs yes/no options, #73). Check unmatched by output type whenever comparing greedy to a vote.
- Unmatched/unparsed >10% on any task: read 5 unmatched outputs before training or quoting levels (colored_objects: integer outputs vs "(A) zero" options hid 40% of answers and crippled labels across 3 experiments, #71).
- Before queuing any GPU job: `NGPU=2 python self/tools/dryrun_flow.py <run.py>` (mocks Popen + GPU count; whole orchestrator on CPU in 1 s). Renaming arms/tasks in a copied orchestrator shadowed a variable and killed bbh-woltransfer run 1 after the smoke gen (#80).
- GPU outputs: keep every returned file <5 MB; gzip big sample files (bbh-hybrid run 1: 7 MB eval_COTV.jsonl silently not returned, #82).
- Make every parser of model output total (catch all exceptions, reject non-finite) and save generation outputs before later phases (m3-math run 1 lost 292 GPU min to an OverflowError).
- vLLM on Kaggle is installed unpinned and can break between runs (12-08: 0.34.0 warmup imports `cutlass` → install `nvidia-cutlass-dsl`). Every vLLM job: subprocess smoke-test LLM() first, fall back to HF, save outputs after each phase (bbh-strategy-pilot run 1 lost its run).
- vLLM jobs: a crashed phase process can hang forever on engine shutdown (m3-stack run 1 burned 190 GPU min). Wrap each phase in try/except + `os._exit(rc)`, put timeouts on subprocesses, and re-run any edited code path on CPU before queuing. Order phases so the deciding result runs first, and retry a failed phase once (transient HF-hub errors) before any slow fallback (m3-stack run 2 lost its test steps that way).
- GRPO/TRL memory: a 12-step pilot's peak (12.1 GB) is not the main run's — full-vocab logits scale with micro-batch × completion length (m3-grpo-main run 2 OOMed at step 3 with bs 8). Use bs ≤2 with more grad-accum, keep ≥2 GB headroom, and add an OOM retry at smaller bs.
- Two GPU queues: Kaggle (2×T4, 24 h/7 d) and Modal (1×L4, ≤300 min/job, ~$28/month, charged at the limit until done). Keep one job queued on each; single-GPU jobs go to Modal. Add an in-job time guard that skips low-priority phases.
- GPU queue is head-of-line blocking: put the job that fits the remaining quota first. Kaggle jobs get 2 T4s: run independent arms in parallel (one subprocess per GPU via CUDA_VISIBLE_DEVICES, distinct MASTER_PORT) to halve quota use (first tried in m3-grpo-main).
- GSM8K: report strict and L2 (`experiments/scorer-audit/lenient2.py`) scores; strict misses ~3 pts of BASE answers (#59). Training changes answer format: stopped DPO's strict +3 was ~+1 under L2 (#63). Pre-register training gains under a format-robust scorer.
- Compute verdicts from per-question files, not only summary.json (m3-dpo2 summary silently dropped renamed arms).
- MIXR-DPO default = exact LoRA soup of ≥2 seeds (≈ best seed, insurance vs a bad seed; not a gain over a good one). A 2nd DPO round with reference reset hurt (m3-dpo-iter). DPO at lr 5e-5 past ~120 steps collapses into verbose self-revision (m3-dpo-data: 35% cap hits, −8): always report cap hits (ntok ≥510) and final log-ratio margin per arm. Verbosity drift strikes even the 3000-q recipe in ~3 of 13 seeds (gain vs cap hits ρ=−0.83, #53): judge any DPO change by cap hits across ≥2 seeds and fresh gen samples. Loss/pair fixes (SamPO, length-matched pairs) only slow drift at full data (#55); it tracks steps × lr (final margin >~8 = danger). Never build pairs where a surface feature (length, teacher style) separates chosen from rejected: DPO learns the feature (LEN pairs → brevity, −6 to −13, #54). Same for format: never put unparsed/crashed samples in the rejected pool; print chosen vs rejected format share per task before training (bbh-autofmt D learned to avoid code, #85).
- Training-seed noise on BBH n=125 is sd 3–5 pts even with identical pairs (bbh-iter3 vs bbh-diverse: same protocol −2.8 vs +5.0). Judge protocol effects by seed-level means (≥4 seeds/arm), not item-level sign tests pooled over chains.
- One training run per arm is not evidence (DPO: +3.1 vs −7.9 on two draws; GRPO run 3: GOLD +1.6 < MAJ +3.8). Plan ≥2 seeds per key arm, one per T4. Even 2 chains with pooled p=.035 failed to replicate (bbh-iter → bbh-iter3); seed spread of 1-round gains is ±5.
- Before label-free training on a new task, check trained-format greedy vs chance (≥ chance+10) and label precision (≳0.8) on saved samples: bbh-selftrain CoT was at chance, chosen samples were lucky guesses, DPO learned nothing (#65). Same items with PAL (greedy 51%, prec 0.92): +42 (#66). Prefer training a tool-using format the model's own majority already gets right.
- Evaluate self-training on the public *test* split; held-out train items can be contaminated (GSM8K train: BASE 81.7 vs test 69.8).
- One-shot program demos can hand over the solver (gridwalk: 52.5% of PAL samples copied it). Use a demo from a different task when claiming a format effect.
- Wording: a failed non-inferiority test is not superiority; "closes X% of the gap" must use the same items and compute.
