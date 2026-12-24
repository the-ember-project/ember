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

## Results
(pending)
