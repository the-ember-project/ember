# m3-dpo-label: is label quality or teacher content the bottleneck for 1.5B DPO on GSM8K?

Session #46 (2026-11-26). Builds on m3-stack / m3-dpo-rep (label-free MIXR-DPO, +3.8 mean over 3 seeds on the
full GSM8K test). Working hypothesis (agenda): label-free training helps when the label source is a stronger solver
than the policy. MIXR's label precision on pair-questions is already ~0.93, so better *labels* may not help; what the
1.5B lacks may be better *solutions* to imitate. This job separates the two and is the first M5 step (match 3B).

## Design
Same 3000 GSM8K-train questions (shuffle seed 2029, first 3000; as m3-dpo-rep). One Kaggle job, 2 T4s.
- 1.5B generation (GPU0, seed 9091): greedy + 7 CoT (T=0.8), greedy + 4 PAL — exactly the MIXR recipe.
- 3B teacher generation (GPU1, seed 9092): Qwen2.5-3B-Instruct greedy + 4 CoT, greedy + 1 PAL, same prompts.
- Arms (DPO + NLL on chosen, LoRA r16, β 0.1, α 1, lr 5e-5, 1 epoch — unchanged recipe; equal pair count E for all arms):
  - **MIXR**: chosen/rejected = 1.5B's own CoT, label = 1.5B CoT+PAL vote (label-free; 4th replicate).
  - **GOLD**: same pair construction with the gold answer as label (label-quality ceiling; uses gold).
  - **T3D**: chosen = 3B CoT samples agreeing with the 3B label (plurality ≥4 of its 7 answers, no gold);
    rejected = 1.5B CoT samples disagreeing with that label (teacher distillation with on-policy negatives; no gold).
- Train seeds: GPU0 trains MIXR, T3D (seed 4051); GPU1 trains GOLD, T3D (seed 4052) → T3D has 2 seeds.
- Eval: greedy CoT on the full GSM8K test (n=1319, never trained on), max_new 512. 3B greedy reference = m3-stack
  `test3b_eval_BASE.jsonl` (85.2, same items, prompt and cap; 275 tok/q, so the cap rarely binds).
- Driver `lab.py` runs the whole pipeline on a 16-question slice first. Analysis: `python analyze.py`.

Prior work: Li et al. 2502.12143 (verified abstract): ≤3B students learn poorly from *much* stronger/longer-CoT
teachers; smaller teachers or mixing helps. A 3B same-family teacher is a small gap, so it should be learnable.

## Prediction (written session #46, before any run)
All comparisons paired on the full GSM8K test, exact sign test.
- **L1 (label-quality ceiling):** GOLD − MIXR ≥ +2.0 and p < .05. Predicted **+1.0 → FAIL** (~25% pass).
- **L2 (teacher content beats self-labels):** mean over the 2 T3D seeds of T3D − MIXR ≥ +2.0, both seeds > 0.
  Predicted **+1.0 → FAIL** (~35% pass).
- **L3 (distillation works at all):** each T3D seed − BASE ≥ +3.0 with p < .05. Predicted **PASS** (≈ +4.5).
- **L4 (M5 check):** best T3D seed ≥ 3B greedy − 2 (≥ 83.2). Predicted ~74.5 → **FAIL**.
- Secondary: MIXR − BASE predicted +3.5 (4th seed); GOLD − BASE predicted +4.5.
- Validity: BASE 67–72; parsed-answer rate ≥ 99% for every arm; E ≥ 1000 pairs; report 3B greedy train accuracy and
  T3D label precision on pair-questions (expected ≥ 0.9). One seed for MIXR/GOLD: a gap < ~2.5 is within seed spread.
- *Addendum (#46, still before any run; criteria unchanged):* after writing the above I re-read m3-dpo (older recipe,
  full test): GOLD +5.5 vs COT-majority +3.1 vs strict MIX +2.35, i.e. GOLD beat label-free by ~2.4 there, which I
  attributed to GOLD covering more hard questions (34.6% vs 15.5%). That raises my L1 pass chance to ~40% (predicted
  GOLD − MIXR ≈ +1.5). T3D also covers questions the student never solves, so the same reading favours T3D.
- Reading: L1 FAIL & L2 PASS → content, not labels, is the bottleneck → scale teacher distillation (M5 route).
  L1 PASS → labels matter → try a stronger label source (3B vote) on own samples. Both FAIL → the DPO recipe saturates
  around +4 whatever the signal; look elsewhere (data volume, iteration: m3-dpo-iter).

## Status
- #46: CPU smoke of the whole pipeline (0.5B as both models, faked labels via ITER_FAKE_LABELS) ran clean, analyze.py
  ran on its output; build_pairs unit-tested on synthetic rows (T3D chosen from teacher texts, rejected from student;
  T3D also covers questions where every student sample is wrong). Queued on Kaggle `lab.py 220` behind m3-dpo-iter.
  Estimate ~185 GPU min (3B gen ~95 min is the long pole).

## Prediction addendum (session #48, before any run): Stage 4, M5 check with a mix7 vote
The job had not started (waiting for GPU quota) when this stage was added. L1–L4 are unchanged.
Stage 4 runs, per arm (BASE, MIXR, GOLD, T3D×2) on the full GSM8K test (n=1319): 2 CoT samples + 5 PAL samples at
T=0.7, equal-weight plurality vote, ties to the earliest candidate (the pre-registered gsm8k-mixvote2 P1 rule, +11.7 there).
Tokens: 3B greedy = 275.4 tok/q (m3-stack test3b_summary), so the M5 cap is 5× = 1377 tok/q.
- **V1 (M5, roadmap definition):** both T3D seeds' mix7 accuracy ≥ 83.2 (3B greedy 85.2 − 2) and mix7 tok/q ≤ 1377.
  Predicted: T3D mix7 ≈ 80.5 (MIXR G3 77.6 in m3-stack + ~2.4 mix7-over-G3 from mixvote2 + ~0.5 for T3D) → **FAIL** (~15% pass).
  Also reported for MIXR and GOLD (one seed each, so they cannot meet M5 alone).
- **V2 (does the training gain survive voting?):** mix7(MIXR) − mix7(BASE) ≥ +2.0 with sign-test p < .05.
  Predicted +1.5 (m3-stack: G3(MIXR) − G3(BASE) = +1.8) → **FAIL** (~35% pass).
- **V3:** mix7(BASE) − greedy(BASE) ≥ +5 and p < .05 (replicates M1 on the full test, at fp16). Predicted +8 → PASS.
- Validity: PAL exec rate ≥ 85% per arm; mix7 tok/q reported; G3 recomputed from the same samples (first 3 PAL) is
  exploratory.
- Implementation (#48): `run.py --phase mix`, lab.py stage 4 (GPU0: T3D, MIXR, BASE; GPU1: T3D, GOLD; deciding arm first).
  CPU smoke of the whole driver passed (0.5B, ITER_FAKE_LABELS=1), and analyze.py prints V1–V3. Estimated +~70 GPU min
  (m3-stack test G3 = 334 s BASE / 517 s LoRA for 3 PAL; mix7 ≈ 3× the tokens); queue limit raised 220 → 275.
  Also fixed (#48): build_pairs crashed on an empty arm (`rng.sample([], E)`), so a failed 3B generation would have
  killed both training steps instead of being tolerated as intended.

## Results (Kaggle 2×T4, 249 min; analysed #52) — confirmatory
Full GSM8K test, n=1319, greedy, max_new 512. Validity: BASE 69.60 (in 67–72), parsed 100% all arms, E=2000 pairs.
Label precision on pair questions: MIXR 0.93, T3D 0.96, GOLD 1.0.

| arm | greedy | − BASE (fixed/broken, p) | mix7 | mix7 tok/q | PAL exec |
|---|---|---|---|---|---|
| BASE | 69.60 | — | 77.33 | 1126 | 89.7% |
| MIXR (4th seed) | 74.07 | +4.47 (167/108, 4e-4) | 79.83 | 1305 | 87.0% |
| GOLD | 74.00 | +4.40 (173/115, 8e-4) | 80.74 | 1315 | **84.0%** |
| T3Da | 75.59 | +5.99 (174/95, 2e-6) | 80.29 | **1505** | 87.7% |
| T3Db | 76.42 | +6.82 (181/91, 5e-8) | 79.83 | **1473** | 88.5% |
| 3B greedy (ref) | 85.22 | | | 275 | |

- **L1 FAIL:** GOLD − MIXR −0.08 (111/112, p=1). Predicted +1.0/+1.5. Gold labels add nothing over the CoT+PAL vote.
- **L2 FAIL (narrowly):** mean T3D − MIXR +1.93 (T3Da +1.52 p=0.20; T3Db +2.35 p=0.052); both > 0 but mean < +2.0.
- **L3 PASS:** T3D − BASE +5.99 / +6.82, both p<1e-5. **L4 FAIL:** best T3D 76.42 vs 83.2 (−8.8 vs 3B greedy).
- **V1 FAIL (M5):** T3D mix7 80.29 / 79.83 < 83.2, and both are over the 1377 tok/q cap (1505/1473) without early stopping.
- **V2 PASS:** mix7(MIXR) − mix7(BASE) +2.50 (118/85, p=0.024). Predicted +1.5 FAIL. **V3 PASS:** mix7(BASE) − greedy +7.73 (p=1e-9).
- Validity note: GOLD's mix7 PAL exec rate 84.0% is below the 85% bar, so its mix7 number (80.74) is flagged.
- Exploratory: the training gain shrinks under voting. Greedy gains over BASE +4.4 to +6.8 become mix7 gains of
  +2.5 to +3.4; mix7 − greedy per arm: BASE +7.7, GOLD +6.8, MIXR +5.8, T3Da +4.7, T3Db +3.4.

**Reading.** Label quality is not the bottleneck (L1): a 0.93-precise self-vote does as well as gold. Teacher content
helps a little in greedy (+1.9 over MIXR, n.s. per seed), but **not after voting** (T3D mix7 ≈ MIXR mix7). Caveat
(review 2026-11-29): T3D's preference term saturates (pair acc 1.0, log-ratio margin ≈ 60 by the end) because 3B text
vs 1.5B text is trivially separable, so T3D is most likely SFT on teacher text via the NLL term, not preference learning.
M5 via 3000-q distillation + mix7 is ~3 points short and over the token cap; PAL-first lossless stopping
(mix7-earlystop, 0.72×) would bring T3D to ~1070 tok/q but not change accuracy.


## Review 2026-12-06 (session #64): L1 wording
'Gold labels add nothing' overstates a one-seed-per-arm null (seed spread of this recipe ~4 points; GOLD also fails PAL-execution validity at 84%). Supported: gold labels **not shown to help** over the MIXR vote; differences of 2–3 points are not ruled out.
