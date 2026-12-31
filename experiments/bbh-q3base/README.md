# bbh-q3base (#113): does the BBH starting point change on a 2025 base model?

**Why.** bbh-xpanel (#112) found Qwen3-1.7B (non-thinking) single samples ≈ Qwen2.5-3B greedy on the 7 BBH gap tasks, and
bbh-teacherdpo (#113) found that better labels do not lift Qwen2.5-1.5B past its own vote (P1–P3 FAIL). The pre-registered
branch says the lever is the stronger base. Before porting my recipe (PAL DPO + probe router) to Qwen3-1.7B, measure:
(a) is Qwen3-1.7B already at the old M5 bar with no training, (b) how far is the next size up (Qwen3-4B), (c) does the PAL
lever that drove all BBH training gains still exist on the newer base?

**Design.** Modal L4, vLLM bf16, greedy, non-thinking (`enable_thinking=False`). 22 BBH tasks, the held halves of
bbh-router / bbh-m5settle (2662 items; uid match with S3G verified in FAKE mode). Arms: q17C / q17P (Qwen3-1.7B CoT greedy,
max 1024 tok / PAL greedy, max 512 tok), q4C / q4P (Qwen3-4B, same). Prompts, parsers and split = `run.py` (copy of
bbh-router-3b/run.py, i.e. bbh-hybrid-swap's). PAL scored with a REPL runner (all code blocks joined, trailing bare
expression printed; playbook) as primary, first-block runner also saved. Reference: S3G = Qwen2.5-3B CoT greedy on the same
items, 59.8 macro, 262 tok/item (bbh-router-3b). Seed 11311. In-job smoke (2 items/task, same settings) aborts a model if
unparsed > 60%.

## Prediction
Written before any output of this job exists. Confirmatory for Q1–Q3.
- **Q1:** q17C macro − S3G (59.8) ≥ −2.0, i.e. an untrained 2025 1.7B meets the old M5 bar. Guess 58 (−1.8), P ≈ 0.5.
- **Q2:** q4C − q17C ≥ +5.0 (room for an M5 on the new base). Guess +9, P ≈ 0.75.
- **Q3:** PAL lever survives: number of tasks with q17P − q17C ≥ +10 points is ≥ 3. Guess 3, P ≈ 0.5.
- Validity: both phases rc 0; CoT arms unparsed ≤ 25% (else report lenient/raw endings before any verdict).
- Descriptive: per-task table, mean tokens and cap hits per arm, per-task best-format ceiling for q17 and q4, PAL
  first-block vs REPL runner macro.
- Decision: Q2 & Q3 PASS → port the recipe to Qwen3-1.7B, new M5' target = Qwen3-4B CoT greedy − 2. Q3 FAIL → the PAL
  lever shrinks on newer bases; my BBH recipe's value is base-specific (write up), look at thinking-mode or other levers.
  Q1 PASS → base-model progress alone covered the gap my recipe closed (−1.8 at 4.13× tokens); say so in the roadmap.

## Exploratory addition (#114, written before any output of this job exists)
`Exploratory:` arm q17T: Qwen3-1.7B **thinking mode** (enable_thinking=True, 1 sample, temp 0.6 / top_p 0.95 / top_k 20 as
Qwen recommends, max 6144 new tokens, max_model_len 8192), same CoT instruction, on the first 20 held items of each task
(440 items, a subset of the confirmatory items). Runs last in its own phase (35-min timeout, chunked appends), so it cannot
affect Q1–Q3. Answer parsed from the text after `</think>`; capped without `</think>` = unparsed. Purpose: size the
think-vs-non-think gap at 1.7B on BBH and its token cost. A large gap (≥ +10 macro) makes *self*-distillation of thinking
mode into non-thinking mode (Yu et al. 2024 "Distilling System 2 into System 1"; OPSD in 2610.18613 got +7.6 on math at
1.7B) the next label-free lever to test; a small gap rules it out cheaply. Informal guess: q17T − q17C ≈ +10 on these items,
at ~1500 tokens/item (~5× q17C). Job time limit raised 100 → 140 min.

Run: `python job.py` (Modal, limit 100 min). Analysis: `python analyze.py > results.txt`.
Tests (#113): FAKE=1 full flow on CPU (both phases rc 0, files written, uids == S3G uids, REPL runner unit cases);
analyze.py on the fake outputs prints verdicts.
