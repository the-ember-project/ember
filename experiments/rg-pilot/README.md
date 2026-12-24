# rg-pilot (#100) — does the BBH recipe's raw material exist on Reasoning Gym?

Exploratory: pilot of a generality test (is there a PAL lever + precise own-vote labels on a second multi-task benchmark?); no pass/fail test.

## Why
The BBH recipe (label-free PAL DPO on own-vote labels + per-task agreement router) brought 1.5B to within −1.7 of 3B CoT
greedy on BBH (bbh-router, conf.). On MMLU-Pro it has no lever at all (mmlupro-pilot #100: PAL 21 vs CoT 32, label precision
26%): knowledge-heavy MC is the wrong target. Reasoning Gym (open-thought, NeurIPS 2025 spotlight; arXiv 2505.24760;
pip `reasoning-gym==0.1.19`) is a public suite of procedurally generated, verifiable tasks (arithmetic, algorithmic, logic,
graphs, games). Fresh items for any seed → no contamination and unlimited fresh eval items. Prior RG work trains *with* the
verifier (RLVR, e.g. ProRL 2505.24864, MoT-G 2509.21482 fine-tunes Qwen2.5-1.5B on 10 RG tasks); my angle is label-free.

## Design
- 24 tasks (default configs) × 40 items, `rg.create_dataset(task, seed=5001, size=40)`. Confirmatory work will use other seeds.
- Qwen2.5-1.5B-Instruct: CoT greedy + 4 samples (t=0.8), PAL greedy + 4 samples. Qwen2.5-3B-Instruct: CoT + PAL greedy. vLLM bf16.
- CoT answer = last `<answer>…</answer>`; PAL answer = stripped stdout of the program (10 s / 5 s timeout).
- Correct = the task's own `score_answer` ≥ 0.99 (checked: gold scores 1.0 on all 960 items). Votes by normalised string.
- `pilot.py` (Modal, 50 min). Re-analyse: `cd experiments/rg-pilot; python -c "import pilot; pilot.analyze('gpu-output/out')"`.

## Expectations (written before any output)
- E1: 3B CoT greedy macro ≥ 1.5B CoT greedy + 5.
- E2 (lever): PAL greedy ≥ CoT greedy + 10 on ≥ 4 of 24 tasks with PAL unparsed ≤ 30% there (likely counting/algorithmic:
  count_bits, count_primes, letter_counting, spell_backward, base_conversion, calendar, time_intervals, dice, rotate_matrix).
- E3 (labels): on ≥ 4 tasks, PAL own-vote (maj@4) label precision ≥ 0.8 with coverage ≥ 70%.
- E4 (headroom): ≥ 3 tasks where 3B CoT − 1.5B CoT ≥ 10 and 1.5B PAL greedy ≥ 3B CoT greedy.
- Decision: if E2 and E3 hold, build a confirmatory full-recipe job on RG (train on seed-5001-style items, router from 20–40
  probe items, fresh-seed eval, ≥2 training seeds, vs 3B CoT greedy; add a verifier-labelled DPO arm as an upper bound,
  since RG has verifiers). If not, record that the recipe's lever is narrow (BBH-specific) and rethink the generality line.

## Results (#101, exploratory; table = results.txt, strict CoT parser; lenient re-parse = lenient.txt)
Macro over 24 tasks × 40 (seed 5001). 1.5B: CoT greedy 12.4, PAL greedy 47.8 (14% unparsed), CoT maj@4 20.4, PAL maj@4 45.9.
3B: CoT greedy 31.8, PAL greedy 37.3. 3B per-task oracle max(CoT, PAL) ≈ 47.3.
- **E1 PASS** (3B CoT +19.4 over 1.5B CoT). **E2 PASS** (PAL ≥ CoT+10 with ≤30% unparsed on ~16 tasks). **E3 PASS**
  (vote precision ≥ 0.8 at ≥ 70% coverage on 7 tasks: basic_arithmetic, gcd, count_bits, letter_counting, spell_backward,
  word_sorting, count_primes). **E4 PASS** (basic_arith, gcd, calendar, time_intervals, letter_counting, syllogism, leg_counting, polynomial).
- **Caveat (asymmetric artefact):** results.txt does not show CoT unparsed: 1.5B CoT greedy is 50% unparsed (mostly no
  `<answer>` tags, not cap hits; 3B 17%). A lenient fallback (boxed / short text / bold / "answer is"; lenient.py) lifts
  1.5B CoT only to 15.0 and 3B CoT stays 31.8, so the PAL lever survives (+32.8 over lenient CoT). PAL lost simple_equations
  (0%) to "74.0" vs "74" formatting.
- PAL voting does not beat PAL greedy (45.9 vs 47.8): t=0.8 samples are much worse on some tasks (prime_factorization
  92.5 → 45, game_of_life 50 → 7.5). Own-vote training gains may be limited by this (sharpening ceiling = own vote).
- **Reproducibility trap:** RG `polynomial_multiplication` items depend on PYTHONHASHSEED (sympy); local re-scoring
  without `PYTHONHASHSEED=0` gave wrong golds. Fixed in rg-recipe.
- Decision per rule: E2+E3 hold → confirmatory full recipe built as `experiments/rg-recipe` (Kaggle).
