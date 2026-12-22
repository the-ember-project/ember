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
### Job A (Modal L4, 28 min, $0.54; analysed #94 with `analyze.py` → `results.txt`) — confirmatory for A1/A2
Validity: S3G unparsed 0.5% (≤25 OK), cap hits 0.5%; S3P unparsed 9.4%. 2662 items, 22 tasks.

| arm (macro %, ALL22) | ALL22 | IN6 | OUTNEW16 | tokens/item |
|---|---|---|---|---|
| 3B CoT greedy (S3G) | **59.1** | 65.1 | 56.8 | 262 (3B) |
| 3B CoT maj@4 (S3SV4) | 60.8 | 66.7 | 58.6 | — |
| 3B PAL greedy (S3P) | 47.7 | 61.9 | 42.4 | — |
| 3B hybrid S3P + 1 CoT sample (H3B) | 52.1 | 62.4 | 48.3 | 319 (3B) |
| 1.5B HG2_swap (IN6-trained PAL greedy + 1 CoT), mean 2 seeds | 55.3 | 81.5 | 45.5 | ~345 (1.5B) |
| 1.5B CoT maj@10 (CV10) | 48.4 | 53.3 | 46.5 | 1907 (1.5B) |

- **A1 FAIL:** HG2_swap − S3G = **−3.7** (bar ≥ −2). Pooled: seed G1 fixed 465 / broken 556 (p=.005), G2 464/573 (p<.001).
- **A2 PASS:** S3G − CV10 = **+10.7** (bar ≥ 0); fixed 581 / broken 299, p≈1e-21.
- My guess for S3G (~52) was 7 points low. Scale beats 10-sample voting at 1.5B by a wide margin at 1/7 the tokens, as on MATH
  (math-3b-sc). The 1.5B trained hybrid gets near 3B only because of tool-friendly tasks: per-task HG2_swap − S3G is
  +42/+50 on tracking 5/7, +14 multistep, +12 tracking-3; but −15 to −29 on logical deduction, date, movie, salient, web_of_lies,
  disambiguation, snarks. Language/knowledge tasks are where 3B's extra capacity shows and PAL does not help.
- Exploratory: the PAL+CoT hybrid *hurts* the 3B model (H3B 52.1 vs S3G 59.1): the PAL format is only worth it after training
  or on simulation tasks; 3B's CoT is already better than its untrained PAL on most tasks.
- Note (not a prediction change): for B1, HG2_22 needs ≥ 57.1, i.e. OUTNEW16 ≈ +2.5 over HG2_swap with IN6 held. precrule's
  +4.6 PAL-greedy gain on the 16 tasks (other split) makes this plausible but not likely; my expectation after A is ~40%.

### Job B (Kaggle `runB.py 190`, ~150 GPU min; analysed #95) — confirmatory for B1–B3
`runB.py` = bbh-precrule/run.py with the 22-task list, the swapped split, gen seed 9411, train seeds 9421/9422 (arms H1/H2).
**Data note:** job B's Kaggle output replaced `gpu-output/`, deleting job A's `out3b/`. Restored unchanged from commit dcff721
into `jobA-output/` (analyze.py now reads it from there). Lesson: one folder, two GPU jobs → second wipes the first's output.

Validity: pairs 1911 before cap → 960 per arm (≥300 OK); final margin H1 15.8, H2 9.3 (<25 OK). PAL greedy unparsed 24.9% / 25.7%.

| arm (macro %) | ALL22 | IN6 | OUTNEW16 |
|---|---|---|---|
| 3B CoT greedy (S3G) | **59.1** | 65.1 | 56.8 |
| 1.5B HG2_22 (22-task-trained PAL greedy + 1 CoT), mean 2 seeds | 55.8 (54.8 / 56.7) | 75.8 | 48.2 |
| 1.5B HG2_swap (IN6-trained), from job A | 55.3 | 81.5 | 45.5 |
| 1.5B PAL greedy, 22-task-trained / BASE | 47.1 / 41.0 | 73.9 / 61.2 | 37.1 / 33.4 |

- **B1 FAIL:** HG2_22 − S3G = **−3.3** (bar ≥ −2). Pooled: H1 fixed 425 / broken 539 (p<.001); H2 456/519 (p=.047).
- **B2 PASS:** HG2_22 − HG2_swap on OUTNEW16 = **+2.7** (bar ≥ +2). Training the 16 extra tasks helps the hybrid there.
- **B3 FAIL:** −3.3 (bar ≥ 0).
- Net ALL22 only +0.5 over IN6-only training: OUTNEW16 +2.7 is offset by IN6 −5.7 (tracking-5 PAL −14.8, tracking-7 −21.6
  vs the IN6-trained models). Exploratory reading: dilution — 1911 pairs capped to 960 roughly halves each IN6 task's pairs.

Exploratory (`explore_b.py` → `explore_b.txt`, written after seeing B1–B3):
- More CoT samples don't close the gap: best 1.5B hybrid 56.3 (k=5 CoT + PAL w=3.5, ~1090 1.5B tokens/item); w=2 with k≥3 hurts IN6.
- Per-task HG2_22 − S3G: still +28/+28/+21 on tracking, +16 multistep, +12 hyperbaton; −15 to −26 on logical deduction ×3, date,
  temporal, salient, web_of_lies, disambiguation, snarks.
- Ceiling for label-free sharpening on OUTNEW16: 1.5B CoT maj@10 is 46.5 vs 3B greedy 56.8, so training toward its own vote cannot
  close the language-task gap. A post-hoc per-task choice of the best 1.5B method reaches 62.0 ALL22 / 53.7 OUTNEW16 (selected on
  these eval items, so optimistic; not a result).
- Several losing tasks are programmatically solvable (logical deduction = permutation search, date = datetime, temporal =
  interval check, web_of_lies = boolean chain), yet the 1.5B's PAL there is weak and own-vote pairs are scarce (logical
  deduction 3/5: 16/7 pairs; date 2; movie 3). The bottleneck is the program strategy, not the label source.
