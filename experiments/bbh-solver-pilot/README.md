# bbh-solver-pilot (#96)

Exploratory: pilot for the M5-BBH lever (agenda step 0). Does giving Qwen2.5-1.5B-Instruct a *generic* constraint-solver
helper inside PAL programs lift greedy accuracy on the logic tasks where it loses 15–29 points to Qwen2.5-3B CoT greedy
(bbh-match3b)? Result decides whether to pre-register label-free DPO in the helper format.

Prior work: VFR-LLM (2606.27281, Qwen3-4B writes finite-domain constraints, fixed solver answers: 0.93 vs SC 0.28 on a
BBH-derived logical-deduction set); Logic-LM / Logic-LM++ (LLM → symbolic solver). New here: 1.5B, a tiny Python helper
(no external solver language), and whether own-vote labels in that format are usable for label-free training.

## Setup
- Items: bbh-hybrid-swap *train* halves (idx[h:] of the Random(1234) shuffle; 125 items/task), tasks: logical_deduction
  3/5/7, temporal_sequences, date_understanding, web_of_lies (750 items). Eval halves untouched.
- Model: Qwen2.5-1.5B-Instruct, vLLM bf16, Modal L4. Max 512 new tokens for programs, 1024 for CoT. Seed 9611.
- Arms (all greedy, plus 4 samples at t=0.8 for P and H to estimate maj@4 and own-vote label precision):
  - **C**: CoT greedy (swap's cot_instr / parse_ans).
  - **P**: PAL greedy, swap's prompt (P0), zero-shot (the trained-model format).
  - **D**: P0 + one chat-turn demo of a *non-BBH* puzzle (3 runners, finishing places, all-different; revised before any GPU output after a local Q4 check showed the pets demo led the model to use object names as the domain) solved with plain `itertools`
    brute force. Controls for "a demo of enumerating assignments" without the helper.
  - **H**: P0 + documentation of a pre-defined helper `solve(variables, domain, constraints, distinct)` (returns all
    assignments satisfying every constraint) + "numbers for orders, True/False for truth values" + `datetime` hint, and the same demo puzzle solved with `solve`.
    The helper source is prepended to the program before execution.
- Parser: swap's parse_pal (mc + Yes/No), unchanged.

## Prediction (written before any output)
Metric: per-task greedy accuracy (%) on 125 items; unparsed rate.
- Q1 (main): H − P ≥ +10 on ≥3 of the 6 tasks. My guess: yes on logical_deduction ×3 (P≈35–45 → H≈55–70), not on date/temporal.
- Q2 (helper vs demo): H − D ≥ +5 macro over the 6 tasks. Guess ~55% likely.
- Q3 (beats own CoT): H macro ≥ C macro + 5. Guess ~50%.
- Validity: H unparsed ≤ 30% per task, otherwise that task's H number is reported as invalid.
Decision rule: if Q1 holds, next session pre-registers label-free DPO on H-format own votes (pair cap per task), evaluated on
the eval halves against 3B S3G per task. If Q1 fails, drop the solver lever for M5-BBH.

Helper robustness (set before any GPU output): `solve` ignores `distinct=True` when the domain is smaller than the variable
list (local Q4 check: the model copied `distinct=True` from the demo into a True/False web_of_lies program, which makes
every program return no solutions). Demo prints only if `solutions` is non-empty (otherwise every option is vacuously true).
Local Q4 check (6 items, not a result): logical-deduction programs are well-formed; errors are wrong transcriptions of
clues; temporal programs ignore the helper; date prints a raw date instead of the option.

Run: `pilot.py` on Modal, limit 50 min (queued #96). Outputs in `out/` (C, Hg/Hs, Pg/Ps, Dg jsonl.gz; summary.json).

## Results (session #97; exploratory, prediction above written in #96 before output)
Modal L4, 14 min, ~$0.28. `analyze.py` → `results.txt`. Swap train halves, 125 items/task, 1.5B.

| task | C CoT | Pg | Dg (itertools demo) | Hg (helper) | H unparsed |
|---|---|---|---|---|---|
| logical_deduction_3 | 55.2 | 19.2 | 29.6 | 46.4 | 32% |
| logical_deduction_5 | 27.2 | 16.8 | 16.8 | 21.6 | 54% |
| logical_deduction_7 | 24.0 | 12.0 | 12.0 | 16.8 | 70% |
| temporal_sequences | 17.6 | 0.8 | 4.0 | 3.2 | 89% |
| date_understanding | 47.2 | 11.2 | 24.8 | 32.0 | 58% |
| web_of_lies | 50.4 | 50.4 | 55.2 | 4.8 | 94% |
| macro | **36.9** | 18.4 | 23.7 | 20.8 | |

- **Q1 FAIL** (H−P ≥+10 on 2/6: LD3 +27.2, date +20.8). **Q2 FAIL** (H−D −2.9). **Q3 FAIL** (H−C −16.1).
  Validity: H unparsed >30% on 5/6 tasks, so the helper format is not usable at 1.5B as prompted.
- H label precision (≥3/4 votes) 50–75% with coverage ≤21%: far below the ≳0.8 rule for label-free training.
- Raw outputs (read 2–3 per task): well-formed LD programs often flip the ordering direction (e.g. "peaches < mangoes"
  for "cheaper than" with position 1 = most expensive) → confident wrong answers; many programs re-define `solve`
  (shadowing the helper) or drop the anchor fact (web_of_lies: missing "X tells the truth" → no unique solution →
  empty print); date programs use `datetime.now()` or print raw dates instead of an option; LD7 programs return no solution.
- **Decision (pre-registered): drop the solver lever for 1.5B.** Constraint transcription, not search, is the bottleneck;
  CoT greedy beats every program arm on these 6 tasks. Next M5-BBH step became label-free per-task routing
  (`../bbh-router-expl/`, `../bbh-router/`).
