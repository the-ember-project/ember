# bbh-selftrain — does label-free self-training transfer to a non-math skill (BBH)?

New direction chosen session #64 (agenda 0b). M3 holds on GSM8K (strict scorer) but has never been tested on a *public*
non-math benchmark (gridwalk was my own task, and its PAL gain needed the demo's solver). Pattern from all M3 work so far:
label-free training helps where the label source (CoT+PAL vote) is a much stronger solver than the policy's CoT.
BBH gives a clean test of that pattern inside one benchmark:
- **Family T** = tracking_shuffled_objects 3/5/7: PAL fits. On bbh-mixvote2's saved tracking_3 samples, the 12-vote label
  (plurality ≥5) covered 75% of items at precision 0.59, vs greedy CoT 0.35 (chance 0.33).
- **Family L** = logical_deduction 3/5/7: PAL fits badly (abstains). Same rule on logical_deduction_5: coverage 0.15,
  precision 0.47, vs greedy 0.27. Weak label source.

Prior work (3 searches, #64): LMSI (Huang 2022) and ScPO (2411.04109) self-train on own-vote labels; PORT (2406.16061) shows
preference optimisation on reasoning traces transfers to symbolic tasks (with gold); SIRLC (2305.14483) uses tracking-shuffled
objects with self-evaluation rewards. What's new here: a tool-assisted (CoT+PAL) vote as the label source at 1.5B, a within-
benchmark contrast of strong vs weak label source, held-out items, and a format-robust scorer pre-registered.

## Design
- Qwen2.5-1.5B-Instruct, BBH (`lukaemon/bbh`), 6 tasks × 250. Each task split by `random.Random(1234)` shuffle: 125 train
  (unlabelled question pool) / 125 held-out. Held-out n=375 per family, 750 total.
- gen (seed 5101, vLLM, T=0.8, 512 tokens): on train items, 8 CoT (greedy + 7) + 5 PAL (greedy + 4; prompts = bbh-mixvote2).
  Label = plurality of the 13 parsed answers if it has ≥5 votes (no gold).
- train: CoT DPO + NLL on chosen (β 0.1, α 1, lr 5e-5, LoRA r16, eff. batch 16, 1 epoch), chosen = CoT sample agreeing with the
  label, rejected = CoT sample disagreeing (incl. unparsed), ≤3 pairs per question. Expected ~1000 pairs → ~60 steps (well
  inside the drift-safe range). One model trained on both families' pairs. Two training seeds S1/S2 (5201/5202), one per T4.
- eval: greedy CoT, BASE/S1/S2, on all 1500 items. **Held-out split = confirmatory**; train split (transductive) = exploratory.
- Scorers: strict = bbh-mixvote2 `parse_cot`; lenient (format-robust, pre-registered) = option letter or unique option text in the
  final non-empty line (option text only if that line contains 'answer'), else strict. Cap hit = ntok ≥ 510.

## Prediction (written before any data from this run exists)
- **H1 (primary):** family T held-out greedy, S − BASE, for **each** seed: pass if ≥ +3 points AND sign-test p < 0.05 under
  the strict scorer AND ≥ +3 under the lenient scorer. Predicted **+6** (range 0 to +15) per seed.
- **H2 (label-source pattern):** gain on T > gain on L (strict, held-out) for each seed. Predicted L gain **+1** (−3 to +4).
- **H3 (whole benchmark):** pooled held-out (n=750) gain ≥ +2, p<0.05, each seed, strict and lenient ≥ +2. Predicted +3.5.
- **Validity:** BASE strict unparsed ≤ 10% on held-out; trained arms' cap-hit rate ≤ BASE + 5 points (else drift caveat).
  Baselines predicted: BASE held-out T 25% (15–40), L 35% (20–50).
- Reported per seed and per criterion as measured. Everything else (per task, train split, label precision, 3 vs 5 vs 7 objects)
  is exploratory.

## Runs
Kaggle (2×T4) `run.py 150` (JOB_MIN 140): in-job smoke first (same model, 2 items/task, 96 tokens, MINV=1), then the full run.
CPU smoke in session #64 with Qwen2.5-0.5B, `--backend hf`, SMOKE_ONLY.
