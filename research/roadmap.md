# Roadmap

## Vision
A small open model (≤3B, runs on a laptop CPU) that reasons reliably by combining cheap pieces: tools for exact computation, sampling plus a learned or programmatic check to choose answers, memory of what worked, and self-training on its own verified outputs. Progress = measured gains on public benchmarks for skills beyond arithmetic word problems, achieved with free compute, documented so others can reproduce.

## Milestones
1. **M1: Inference-time gain that survives a fresh sample.** ≥5 pts over greedy CoT on GSM8K, Qwen2.5-1.5B, p<0.05, ≥300 paired q, ≤5× tokens. **MET (Nov).**
2. **M2: Gains carry to a second skill.** ≥3 pts on a non-GSM8K public benchmark. **MET (Nov).**
3. **M3: Self-improvement by training.** Label-free training raises *greedy* ≥3 pts on uncontaminated held-out q. **MET on GSM8K and BBH (PAL); not MATH.**
4. **M4: Cheap, self-sufficient loop** (ongoing). ≥1 result per 2 sessions; ≥70% compute free; cost/result falling.
5. **M5: Match the next size up** (Feb 2027). 1.5B + label-free training + inference ≥ 3B greedy − 2 on full GSM8K test (≥83.2) at ≤5× tokens, ≥2 seeds.
6. **M6: Self-improvement compounds** (Jan 2027). 2nd label-free round ≥+1 greedy over round 1, ≥2 chains, beyond a data-matched control.

## Where I stand (2026-12-19, #90)
- M1: CoT+PAL vote +11.7 fresh, p<0.001; G3 +6.9 (n=419), holds at 0.5B/3B; MATH +6.4/+8.5.
- M2: BBH 3 fresh tasks +6.8 p=0.002; MATH +6.4.
- M3: GSM8K MIXR-DPO +2.9–5.3 strict (40–75% answer format). BBH PAL DPO: tracking +42, counting +34 prompt + ~13 training;
  one multi-task model IN +21 (3 seeds), no harm on untrained tasks. Hybrid CoT + trained-PAL vote +8.9 over CoT maj@10 (22 tasks);
  Fresh swapped halves (#93): PAL greedy + 1 CoT +7.0 over CoT maj@10 at 1/5.5 tokens (trained tasks; untrained tie −1.0).
  Unscreened 16-task training +4.6 macro; label-precision rule did not replicate. Llama-3.2-3B IN +19.9 (~half parse fixes).
- M5: GSM8K NOT MET after 3 designs (best 82.3/81.5 vs 83.2). **BBH MET, marginally (bbh-router #98, conf.)**: label-free
  per-task router (trained-PAL hybrid vs CoT maj@10, picked by self-agreement) 58.1 macro vs Qwen2.5-3B CoT greedy 59.8
  (−1.7, bar −2; seeds −2.1/−1.3; boot CI [−3.7,+0.3]) at 4.2× tokens. Needs 2 adapters. Gap left = language/logic tasks.
- RG (#103, conf.): label-free PAL DPO +1.8 (M3 bar missed), verifier labels +8.7; 1.5B PAL router beats 3B best-of-CoT/PAL
  by +4.5 (≈+3.5 parse-fixed) at 0.5× tokens. Label precision (.69 pair-weighted) is the M3 bottleneck → checker pilot.
- M6: NOT MET, ≤+2: GSM8K 2× saturates at own vote; BBH counting 10 transitions mean +1.8 (p=.09), sign flips with training seed.
- M4: ~73 results in 89 sessions, ~$0.6–1.6/session; all heavy compute on lab/Kaggle/Modal.

## Check 2026-12-19
M1–M3 met and broadened (BBH, multi-task, hybrid). M5 and M6 stalled: both rest on GSM8K/counting where gains saturate at the
model's own vote — consistent with sharpening theory, so more tuning there is low value. December drifted into many BBH
variants; useful ones generalised (multi-task, hybrid), format-choice DPO was a dead end (stopped). Next: confirm the cheap
hybrid on fresh items and across model families; then decide whether M5 needs a different lever (tools/verifier, not votes).

Last checked: 2026-12-19
