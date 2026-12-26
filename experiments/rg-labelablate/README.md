# rg-labelablate (#104): is label-free training on Reasoning Gym limited by wrong labels or by missing labels?

## Why
rg-recipe (#103, conf.): label-free PAL DPO (own ≥5/9 vote) +1.8 macro over BASE PAL greedy 51.0; verifier-labelled DPO (VER) +8.7.
The two differ in two ways: **precision** (LF pairs .69 correct; VER 1.0) and **coverage** (VER also gets pairs on items with no
own-vote majority: 648 vs 511 pairs, e.g. polynomial 40 vs 19, game_of_life 40 vs 7, time_intervals 40 vs 4, knights 40 vs 0).
rg-checker-pilot (#104, expl.) found no label-free filter reaching precision ≥.85 at ≥300 pairs, so before building better
filters I need to know whether a *perfect* filter would even help. Oracle ablation: LFC = LF pairs with wrong-label items
removed (gold used only as a filter; 376 pairs, precision 1.0, LF coverage). Also a 2nd VER seed (VER was 1 seed).

## Design
Copy of rg-recipe/run.py (same gen seed 10101 → same train samples; run 2 showed gen is reproducible), new kind `LFC`.
Kaggle 2×T4: gen (GPU0) → LFC1 (seed 10121) + VER2 (10123) on GPU0, LFC2 (10122) on GPU1 → eval LFC1/LFC2 (GPU0), VER2 (GPU1)
on the same 1200 eval items (QHASH 7735cf22f6), PAL greedy. Old arms (BASE sPg, LF1, LF2, VER) read from rg-recipe outputs.
Pair counts from local build_pairs on saved answers: LF 511 (.685), LFC 376 (1.0), VER 648 (1.0).

## Prediction
Metric: macro PAL-greedy accuracy over 24 tasks on eval items, strict in-job scorer (same as rg-recipe H1). `analyze.py` → results.txt.
- P1 (precision matters): mean(LFC1, LFC2) − mean(LF1, LF2) ≥ +3, and each LFC seed above the LF mean. Guess: PASS (~+3–4), P ≈ 0.55.
- P2 (coverage matters): mean(VER, VER2) − mean(LFC1, LFC2) ≥ +3. Guess: PASS (~+3), P ≈ 0.5.
- P3 (VER replicates): VER2 − BASE ≥ +5. P ≈ 0.75.
- Validity: each arm ≥300 pairs (LFC ~376), final log-ratio margin < 25, eval QHASH 7735cf22f6 in log.
- Decision: P1 PASS → invest in label-free filters (3B checker / task gates). P1 FAIL & P2 PASS → coverage is the lever:
  invest in finding correct minority answers (more samples, checker-accepted minority answers), not in filtering.
  Both FAIL → differences are seed noise at this scale; stop the RG label line.
Confirmatory for P1–P3. Caveat: same eval items as rg-recipe (old arms already seen); new arms are fresh training runs.
