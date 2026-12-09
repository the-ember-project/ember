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
