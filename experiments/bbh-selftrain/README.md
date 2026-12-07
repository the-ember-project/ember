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

## Results (session #65; Kaggle 82 GPU min; `results.txt`, `precision_by_agreement.txt`) — confirmatory criteria as measured
Held-out (n=375 per family, 125 per task), greedy CoT, strict scorer (lenient gave identical numbers on every arm):

| | T (tracking) | L (logical) | pooled n=750 |
|---|---|---|---|
| BASE | 21.9 | 28.8 | 25.3 |
| S1 | 21.3 (−0.53, 38/40, p=.91) | 28.0 (−0.80, p=.84) | 24.7 (−0.67, p=.77) |
| S2 | 26.7 (+4.80, 54/36, p=.07) | 29.6 (+0.80, p=.85) | 28.1 (+2.80, 108/87, p=.15) |

- **H1: FAIL** (both seeds: S1 −0.53; S2 +4.80 meets the size bar but p=.07).
- **H2:** T gain > L gain for both seeds as measured (S1 −0.53 > −0.80; S2 +4.80 > +0.80), but S1's "pass" is a difference of two nulls; not evidence for the label-source pattern.
- **H3: FAIL** (S1 −0.67; S2 +2.80, p=.15).
- **Validity: PASS.** BASE unparsed 8.5% (T) / 6.9% (L) ≤ 10%; cap hits trained 7.6–8.3% vs BASE 7.7–10.1%. Baselines inside predicted ranges (T 21.9 in 15–40, L 28.8 in 20–50).

**Diagnosis (exploratory).**
1. **BASE CoT is at chance on 5 of 6 tasks.** Held-out greedy vs chance: tracking 3/5/7 = 34.4/20.0/11.2 vs 33.3/20.0/14.3; logical 3/5/7 = 48.0/22.4/16.0 vs 33.3/20.0/14.3. Mean CoT *sample* accuracy on tracking 23.2% (chance averaged over 3/5/7 = 22.6%). Two hand-read "correct" greedy tracking_5 outputs both had broken state tracking (states never updated, or two people holding the same partner) and reached the right letter by luck. So a chosen CoT that agrees with the label mostly carries no correct reasoning to reinforce. On GSM8K (#47), 72% of fixes came where the model's own samples already reasoned to the answer; here there is nothing to sharpen.
2. **Labels were weaker than calibrated:** precision 0.53 (T) / 0.46 (L) vs 0.59 estimated from bbh-mixvote2's tracking_3 alone (the 5/7-object tasks are harder). Chosen-correct pairs: 282/533 (T), 203/447 (L).
3. **DPO barely moved:** final DPO loss 0.72 / 0.68 (≈ ln 2), final log-ratio margin −0.05 / +0.65 (GSM8K stopped seeds are several units). Contradictory pairs cancel out. S2's +4.8 on T is the size of the seed-to-seed noise seen here (S1 vs S2 on T differ by 5.3).
4. **PAL is the only above-chance solver on T:** PAL sample acc 34.7%, greedy PAL 51.5% (gen split); PAL-only vote at ≥3/5 agreement has precision 0.79 at coverage 0.34, and ≥4/5 precision 0.94 at coverage 0.09. On L nothing is a strong label source (best precision ~0.55).

**Lesson.** Label-free self-training needs a policy that is already above chance in the format being trained: agreement-filtered labels can't create reasoning that the samples don't contain. Pre-screen tasks: trained-format greedy ≥ chance + 10 points and a label precision ≳0.8 on the gen split. Follow-ups that meet it: (a) train **PAL** on tracking toward the high-agreement PAL vote (policy above chance, precision 0.79); (b) CoT DPO on BBH tasks where 1.5B CoT is well above chance and SC beats greedy.
