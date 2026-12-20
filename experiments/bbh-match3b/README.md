# bbh-match3b — can label-free-trained Qwen2.5-1.5B + cheap hybrid match Qwen2.5-3B on BBH? (M5 on a second benchmark)

## Why
M5 (match the next size up) failed on GSM8K in 3 designs: gains there saturate at the model's own vote. On BBH, label-free
PAL DPO gives large gains on trained tasks (swap P4 +18.6, precrule +4.6 macro over 16 unscreened tasks) and the cheap hybrid
(PAL greedy + 1 CoT sample) keeps them at 1/5.5 the tokens of CoT maj@10. Does that reach the 3B model's level on 22 tasks?

Items: bbh-hybrid-swap's eval halves (22 tasks × 125 = 2662 items after its validity filter; `run.py` copied unchanged from
bbh-hybrid-swap, so split, prompts and parsers are identical).
- **Job A (Modal L4, `run3b.py`, #93):** Qwen2.5-3B-Instruct, CoT greedy (S3G), PAL greedy (S3P), 4 CoT samples t=0.8 (S3S). Seed 9311.
- **Job B (Kaggle, to build #94+):** Qwen2.5-1.5B, label-free multi-task PAL DPO on *all 22* tasks' swap training halves
  (pair cap 960, ~120 steps, 2 fresh seeds), PAL greedy eval on the eval halves; HG2_22 = trained PAL greedy (w=2) + CoT
  sample #1 from bbh-hybrid-swap's COTV file (same items).

## Prediction (written 2026-12-20, #93, before any 3B output exists)
Metric: macro accuracy over ALL22 (mean of per-task %), swap eval halves. Existing 1.5B numbers (from bbh-hybrid-swap, already
seen): HG2_swap (IN6-trained) 55.3, CV10 (1.5B CoT maj@10) 48.4, CV1 40.3, BASE PAL greedy 41.0.

| # | Criterion | Pass if | Predicted |
|---|---|---|---|
| A1 | HG2_swap − S3G (IN6-trained 1.5B hybrid vs 3B CoT greedy) | ≥ −2 | PASS (~60%), S3G guess ~52 |
| A2 | S3G − CV10 (scale vs 10-sample voting at 1.5B) | ≥ 0 | PASS (~65%) |
| B1 | HG2_22 (mean of 2 seeds) − S3G (**M5-BBH**) | ≥ −2 | PASS (~65%) |
| B2 | HG2_22 − HG2_swap on OUTNEW16 (training the 16 helps the hybrid there) | ≥ +2 | ~50% |
| B3 | HG2_22 − S3G | ≥ 0 | ~50% |

Reported without threshold: tokens/item (HG2 1.5B tokens vs S3G 3B tokens); S3P; a 3B hybrid (S3P greedy + S3S sample 1,
w=2) as the "same method at 3B" reference; per-task deltas; pooled sign tests.
Validity: S3G unparsed ≤ 25% overall (else read 5 raw outputs and report as parse-limited); job B pairs ≥ 300 per arm,
final log-ratio margin < 25.
Caveats known in advance: the 6 IN tasks were chosen on bbh-hybrid's held halves (= swap training halves) and votepred picked
boolean/multistep on these eval halves (see bbh-hybrid-swap README); the w=2 hybrid rule was tuned on bbh-hybrid's held halves.
Job B trains on all 22 tasks, which removes the task-selection advantage of HG2_swap.

## Results
(pending)
