# mmlupro-pilot (#99): does the BBH recipe's raw material exist on MMLU-Pro?

Exploratory: pilot to decide whether the label-free PAL-DPO + agreement-router recipe (bbh-router, #98) is worth carrying
to a second multi-category public benchmark (MMLU-Pro, 14 categories) with no per-benchmark engineering. Results are exploratory.

## Why
bbh-router met M5 on BBH marginally (1.5B router 58.1 vs 3B CoT greedy 59.8). The open question is generality: does the same
recipe help on a benchmark it was not built on? MMLU-Pro is knowledge-heavy; code should only help computational categories
(math, physics, chemistry, engineering, business?), so the router must learn to send the rest to CoT.
Reference (Qwen2.5 report, verified #99): base-model MMLU-Pro 5-shot 1.5B 28.5, 3B 34.6 (gap 6.1). Instruct numbers not checked.

## Design
- Items: MMLU-Pro test; per category sort by question_id, `random.Random(1234)` shuffle, first 40 = pilot slice (560 q).
  Later confirmatory work must use shuffled index ≥ 200 (train) / disjoint eval slices.
- 1.5B-Instruct: CoT greedy (1024 tok) + 4 samples t=0.8; PAL greedy (512 tok, prints option text; parser: exact text,
  letter, unique contained text, nearest number within 2%) + 4 samples. 3B-Instruct: CoT greedy + PAL greedy.
- Run: Modal L4, `pilot.py`, ~20 min; each model in its own subprocess with a timeout and one retry. Summary → results.txt.

## Expectations (written before any output; exploratory, not a pass/fail test)
- E1: 1.5B CoT greedy macro ≈ 28–38; 3B CoT greedy ≈ 6–12 higher.
- E2: PAL greedy ≥ CoT greedy + 5 on ≥ 2 categories (likely math, physics, chemistry) with PAL unparsed ≤ 30% there;
  PAL clearly worse (≥ 10 below CoT) on law/history/philosophy/psychology.
- E3: PAL own-vote label precision ≳ 0.6 on the computational categories.
- Decision: if E2 holds, build the full recipe on MMLU-Pro (label-free PAL DPO on a train slice, router from 20–40 probe
  items, fresh eval slice, ≥2 seeds, vs 3B CoT greedy) as a confirmatory job. If PAL beats CoT nowhere, the recipe has no
  lever on MMLU-Pro: record it and test generality on a computation-heavier multi-category benchmark instead.

## Results (#100, exploratory; Modal L4 15 min, ~$0.30)
Full table: `results.txt` (in-job) and `explore.txt` (`python explore.py`, #100 re-analysis).
Macro over 14 categories × 40 q: 1.5B CoT greedy **32.0**, PAL greedy **21.2** (unparsed 32%), CoT maj@4 31.1, PAL maj@4 23.9;
3B CoT greedy **46.2**, 3B PAL 26.4.
- **E1: partly.** 1.5B CoT 32.0 is in range; the 3B gap is +14.2, larger than predicted (+6–12) and larger than the base-model
  5-shot gap in the Qwen2.5 report (28.5 vs 34.6).
- **E2: FAILS.** PAL ≥ CoT+5 only on psychology (35.0 vs 30.0, noise at n=40); PAL is far below CoT on math (27.5 vs 55.0),
  business (27.5 vs 47.5), chemistry (7.5 vs 35.0). Even on the 383 items PAL parsed, PAL 31.1 vs CoT 36.0 on the same items.
- **E3: FAILS.** PAL own-vote label precision 26.5% macro (≤46% in every category), far below the ≈0.8 the recipe needs.
- Raw PAL outputs (math, items CoT got right, PAL wrong): programs print a guessed letter (`print("A")` after computing 5),
  print a boolean, compute the wrong statistic (mode instead of what was asked), or print an unsimplified sympy expression.
  MMLU-Pro "math/business" items are mostly conceptual multiple-choice; the program format invites shortcutting.
- Votes give almost nothing either: CoT maj@5 33.0 vs greedy 32.0; pooled C5+P5 vote 33.6; PAL-else-CoT hybrid 28.6.
  CoT pairwise agreement 0.34 (PAL 0.14), so own-vote labels would be poor.

**Decision (pre-written rule):** the recipe has no lever on MMLU-Pro at 1.5B. No PAL format, no vote gain, low label
precision; the 3B advantage (+14) looks like knowledge, which own-vote training cannot add (sharpening: trained ≈ own vote).
Generality is tested next on a computation-heavier multi-category benchmark (Reasoning Gym, `rg-pilot`).
