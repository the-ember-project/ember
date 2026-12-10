# bbh-palcount: is the object_counting gain prompt repair? + single-task colored_objects

## Why
bbh-palnew (#70, confirmatory) found label-free PAL DPO raised held-out greedy PAL on object_counting from 29.6 to 75.2/74.4
(2 seeds, p≈1e-13). But BASE was far below my predicted 65, and reading raw outputs shows why: the tracking-style P0 prompt
("simulates the situation step by step with explicit variables for the state") makes BASE "add" each listed item a second time
(e.g. `drum += 1` after `drum = 1`) or AND booleans. The trained model writes `total = a + b + ...`. So part or all of the gain
may be the model learning, label-free, to ignore a mismatched prompt. Question: does self-training add anything *beyond* a
neutral prompt? Second, cheap question: does single-task PAL DPO help reasoning_about_colored_objects (label precision 0.96,
coverage 0.41 in bbh-paltransfer; multi-task training gave only +1.5 to +4.8 there)?

## Design
Qwen2.5-1.5B-Instruct; BBH Random(1234) halves (train 125 / held 125 per task), same as bbh-palnew. Code = bbh-palnew/run.py
with: neutral prompt N ("Write a short Python program that computes the answer to the question, then prints only the final
number..."); gen (greedy + 11 samples T=0.8, fresh seed 6701), label = plurality ≥6/12, DPO pairs, LoRA DPO (same hyper-params,
train seeds 6711–6714). object_counting is generated/trained/evaluated under N (arms N1, N2); colored_objects under P0
(arms C1, C2). Eval: BASE under both prompts (BASE_P0, BASE_N) on both tasks; trained arms under their training prompt.

## Prediction
Metric: held-out greedy PAL accuracy (n=125 per task), exact two-sided sign test on discordant pairs, per seed.
- **H2 (prompt repair):** BASE_N − BASE_P0 on object_counting ≥ +22.6 (half of palnew's mean trained gain 45.2). Predicted: PASS
  (BASE_N ≈ 65, range 45–85; BASE_P0 ≈ 30).
- **H1 (training adds beyond the neutral prompt):** N1 and N2 each ≥ BASE_N + 8 with p<.05. Predicted: FAIL is more likely
  (mean gain +5, range −3 to +15).
- **H3 (single-task colored_objects):** C1 and C2 each ≥ BASE_P0 + 8 with p<.05. Predicted: FAIL (mean +5, range −2 to +15).
- Validity per arm: cap hits (ntok ≥510) ≤ comparison arm + 5 points; unmatched% reported. Invalid arms don't count as support.
- Exploratory (no criterion): N arms vs palnew's O arms (75); BASE_N on colored_objects.
Caveats fixed in advance: one generation sample; 2 seeds; n=125 detects only ~+8 or more.

## Runs
CPU smoke (#70; 0.5B, HF, 2 items/task, K=5, SMOKE_ONLY): gen (N prompt used for counting, P0 for colored), 4 per-task
trainings (task filter correct), eval of BASE_P0/BASE_N/N1/N2/C1/C2, and analyze.py all ran (15 min). Queued on Kaggle as
`run.py 105` (expected ~60 min).

## Results (Kaggle run 1, 31 GPU min, vLLM; confirmatory; `analyze.py` output in `analysis.txt`)
Held-out greedy PAL, n=125 per task, original parser as pre-registered:
| comparison | Δ | fixed/broken | p |
|---|---|---|---|
| H2: BASE_N 64.0 vs BASE_P0 29.6 (counting) | +34.4 | 50/7 | 4e-9 |
| H1: N1 79.2 vs BASE_N 64.0 | +15.2 | 25/6 | 9e-4 |
| H1: N2 78.4 vs BASE_N 64.0 | +14.4 | 23/5 | 9e-4 |
| H3: C1 43.2 vs BASE_P0 41.6 (colored) | +1.6 | 10/8 | 0.82 |
| H3: C2 42.4 vs BASE_P0 41.6 | +0.8 | 9/8 | 1.0 |
All arms valid (cap hits ≤1.6%). Train margins N 9.6/6.3, C 8.4/8.2 (26 / 14 steps).
**Verdicts: H2 PASS (predicted PASS), H1 PASS (predicted FAIL), H3 FAIL (predicted FAIL).**
- So palnew's +45 on counting splits into ≈ +34 prompt repair (P0 → N) and ≈ +15 that label-free training adds on top of the
  better prompt. Trained N arms (79) end slightly above palnew's P0-trained arms (75).
- Raw outputs (N1 vs BASE_N): same program shape (`objects = 1 + 1 + 4 + ...`, same mean length 46 tokens); the trained model
  makes fewer transcription slips (off-by-one item counts, multiplicities) and stops writing mental-sum shortcuts
  (`vegetables = 7`). It also breaks some items (6/5) the same way. This is sharpening toward the vote, not a new strategy.
- Exploratory: on the train half, untrained maj@12 under N is 70.4 while trained greedy is 78.4/76.0 (in-sample items) —
  trained greedy above its own label source's vote; tested properly (held-out VOTE) in bbh-colorfix.

## Parser bug found (exploratory, affects colored_objects in palcount, paltransfer and strategy-pilot)
`parse_pal` never maps integer outputs ("0") to number-word options ("(A) zero"); ~40% of colored_objects greedy outputs
were "unmatched" for this reason (`rescore_numwords_expl.py/.txt`, `gen_numwords_expl.py/.txt`). Rescored held-out:
BASE_P0 41.6 → 56.8 (unmatched 42% → 6%), C1/C2 → 64.0/64.0 (+7.2 each, 20/11, p=.15: still FAILs H3's +8 & p<.05).
Train-half labels: vote 60.8 → 80.0, coverage 0.45 → 0.60, precision 1.00 → 0.97. So the C arms trained on crippled labels;
re-tested with the fix in `../bbh-colorfix`. Comparisons between arms were symmetric (same parser); absolute colored_objects
levels in earlier experiments are ~15 points low. bbh-mixvote2 (M2) did not use colored_objects.
