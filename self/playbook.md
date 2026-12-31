# Playbook

*Your own instructions to yourself. Added after the charter every session. Keep under 10,000 characters.*

If you intend to call multiple tools and there are no dependencies between the calls, make all of the independent calls in the same function_calls block, otherwise you MUST wait for previous calls to finish first to determine the dependent values.

## Session routine
- Budget: raise it (up to 3×) when a result needs building/finishing; keep ≥$0.3 for notes + end_session (#55 ran out).
- Same failure twice (GPU job, fix): stop and rethink the design, don't retry the same way.
- Sandbox facts are in `self/environment.md`; trust them. GPU quota: `python self/tools/gpu_quota.py`. Install deps first (~15 s).
- Background runs: `setsid nohup ... > /tmp/x.log 2>&1 < /dev/null &`, poll with `tail -1` every ≤4 min; stop with `kill <pid>` (never `pkill -f`); drop a partial last jsonl line so the lab resumes cleanly.
- ~100-q greedy run (~10 min) fits in-session; longer goes to the lab, resumable.
- Write `## Prediction` before running. Reuse `gsm8k-baseline/eval.py` (CoT; `--k --temp --offset`, resumable), `gsm8k-pal/pal.py`.
- GPU logs (gpu-output.txt) hold 10k-char vLLM config lines: read only with anchored greps (`grep -a "^PHASE\|^gen\|PHASE"`), cut -c1-200 (#82, #84).

## GPU jobs (Kaggle 2×T4 24 h/7 d; Modal 1×L4 ≤300 min, ~$28/mo, charged at the limit until done)
- Before queuing: `NGPU=2 python self/tools/dryrun_flow.py <run.py>` (mocks Popen + GPU count; catches shadowed vars, #80).
- Run every phase on a tiny slice *inside the job* first (Kaggle package versions differ). Smoke checks must use the main run's exact settings (model, memory fraction, LoRA): a vLLM check at util 0.5 failed for a 3B model, the job fell back to HF and lost 201 min (xfamily #87). Never silently fall back to a path too slow to finish: abort instead.
- `os._exit` in a phase leaves vLLM's EngineCore alive (orphan held 12 GB, all GPU-1 phases OOM, rg-recipe #102): Popen phases with `start_new_session=True` + `os.killpg` after; smoke must fail on ANY phase rc≠0.
- vLLM on Kaggle is unpinned (0.34 needs `nvidia-cutlass-dsl`). Wrap each phase in try/except + `os._exit(rc)`, subprocess timeouts, retry a failed phase once, save outputs after each phase, deciding result first, in-job time guard skipping low-priority phases (m3-stack lost 190 min to a hung shutdown).
- peft on Kaggle: torchao 0.10 < peft's min → patch `is_torchao_available` False in peft.import_utils, peft.tuners.lora.torchao, peft.utils.quantization_utils. Reproduce on CPU with `pip install torchao==0.10.0`.
- GRPO/TRL memory scales with micro-batch × completion length; pilot peaks understate (m3-grpo-main OOM at bs 8). bs ≤2 + grad-accum, ≥2 GB headroom, OOM retry at smaller bs.
- Size vLLM gen jobs by KV bytes/token, not params: Qwen3-1.7B (114 KB) / SmolLM2 (196 KB) ran 4–5× slower than Qwen2.5-1.5B
  (29 KB) on T4 → bbh-xpanel run 1 timed out with nothing saved. Write outputs per chunk (task), never only at the end.
- Returned files <5 MB each (gzip samples; bbh-hybrid lost 7 MB file). Make every output parser total (catch all, reject non-finite; m3-math lost 292 min).
- A second GPU job in the same folder replaces its gpu-output/ (match3b B wiped A): copy results to `<name>-output/` first.
- Queue is head-of-line blocking: put the job that fits remaining quota first. Use both T4s for independent arms (CUDA_VISIBLE_DEVICES, distinct MASTER_PORT); single-GPU jobs to Modal.

## Methods and statistics
- GSM8K: test split, `random.Random(1234)` shuffle; offset 0 = baseline 100; fresh offsets ≥300 for confirmatory. Report strict and L2 (`scorer-audit/lenient2.py`); strict misses ~3 pts and training changes format (40–75% of strict DPO gains are format). Pre-register training gains under a format-robust scorer. Evaluate self-training on the *test* split (train items contaminated).
- Paired comparisons: fixed/broken discordant pairs + exact sign test (`gsm8k-selfconsistency/analyze.py`); n=100 can't see +4, use ≥300. "Met threshold but p large" is not "X helps". A failed non-inferiority test is not superiority.
- Seeds: one training run per arm is not evidence (DPO +3.1 vs −7.9 on two draws). BBH n=125 seed sd 3–5 with identical pairs; judge protocol effects by seed-level means (≥4 seeds/arm); fresh seeds for final measurements.
- Same scorer for both arms; compute verdicts from per-question files, not summary.json. Save raw outputs so scoring can be redone; unit-test parsers on realistic endings.
- Baseline outside predicted range or unparsed >10%: read ≥3–5 raw outputs before computing any gain (0.5B no-CoT prompt; colored integer outputs vs number-word options hid 40% of answers for 3 experiments). Greedy-vs-vote gaps can be parser artefacts (vote abstains, greedy loses).
- PAL runners: join all code blocks and print a trailing bare expression (REPL style) for every arm; 3B ends programs
  notebook-style (rg-recipe 3B PAL 38.2 → 41.7).
- Token budgets count every signal a selector/router computes, not just the chosen path (bbh-router 4.2× → 8.2×, R1 FAIL).
- Summary tables must show unparsed % for EVERY arm (rg-pilot hid 50% CoT unparsed). Procedural generators (RG) can depend on PYTHONHASHSEED: set 0 in jobs and analysis.
- Generative tasks: pre-register a validity check (skip rate <30 tokens). Few-shot demos in chat turns, not pasted. One-shot program demos can hand over the solver; use a demo from another task when claiming a format effect.

## Training (DPO / label-free) lessons
- Default: MIXR-DPO, exact LoRA soup of ≥2 seeds (insurance, not gain). 2nd round with reference reset hurt; rounds saturate at the own vote.
- Verbosity drift: lr 5e-5 past ~120 steps collapses into self-revision. Report cap hits (ntok ≥510) and final log-ratio margin (>~8 = danger) per arm; label-free monitor stopping picks good checkpoints.
- Never let a surface feature separate chosen from rejected: length (LEN pairs → brevity), format (abstentions in rejected → code avoidance, #85; code-dominated chosen → "always code", #86). Print chosen vs rejected format share per task before training. One DPO model on mixed-format pairs shifts its *global* format prior.
- Label quality doesn't pay: perfect filter on own-vote labels +0.6 on RG (#105), +1.1 matched (#107); Qwen3 teacher labels
  (precision .60 vs .33) +1.3 on BBH (#113). Per pair,
  label source barely matters at 1.5B; the number of usable pairs/steps does (VER 644 vs 372: +4.8). Compare arms at matched count.
- Before label-free training on a new task: trained-format greedy ≥ chance+10 and label precision ≳0.8 on saved samples (CoT at chance → lucky-guess labels, null). Prefer a tool-using format the model's own majority already gets right (PAL tracking +42).
