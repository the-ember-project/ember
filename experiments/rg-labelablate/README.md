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

## Results (#105; Kaggle 131 min; `results.txt`) — confirmatory for P1–P3
Validity: LFC1/LFC2 372 pairs (precision 1.0), VER2 644; final margins 24.3 / 17.8 / 20.2 (all < 25, LFC1 close); eval
QHASH 7735cf22f6 in log; all phases rc=0. Unparsed: BASE 13.2, LF1 18.6, LF2 14.6, VER 14.2, LFC1 15.8, LFC2 15.2, VER2 12.8.

| arm | BASE | LF1 | LF2 | LFC1 | LFC2 | VER | VER2 |
|---|---|---|---|---|---|---|---|
| macro PAL greedy | 51.0 | 50.9 | 54.8 | 53.2 | 53.7 | 59.7 | 57.6 |

- **P1 FAIL**: LFC mean 53.4 − LF mean 52.8 = **+0.6** (bar +3; per-seed +0.3/+0.8). Removing every wrong own-vote label barely helps.
- **P2 PASS**: VER mean 58.6 − LFC mean 53.4 = **+5.2** (bar +3).
- **P3 PASS**: VER2 − BASE = **+6.6** (bar +5); VER replicates (two seeds +8.7/+6.6).
- Decision rule as written: coverage, not precision, is the lever.

Exploratory decomposition (gen_answers, VER-eligible items = ≥1 correct and ≥1 wrong sample, 607 items): own ≥5/9 vote right 258,
vote wrong 23, **no majority 326**. VER's extra coverage is almost all *contested* items with no majority (knights 34, time_intervals 31,
zebra 25, game_of_life 23, base_conversion 36...). Lowering the label threshold does not reach them: the plurality answer on
no-majority items is correct only 37–48% of the time (481 items with top count 2–4: 176 correct; 167 with top count 4: 80).
The checker pilot (#104) already showed 1.5B self-checks fail on exactly these search/simulation tasks.
Reading: on RG, label-free DPO is capped by what the model's own majority already gets right (sharpening); a perfect filter on
own-vote labels adds ~+0.5, noisy labels (precision .69) cost little. The remaining +5 needs answers only an external verifier
can pick out. Per-task seed variance is large (game_of_life VER 58 vs VER2 0; maze LFC1 36 vs LFC2 0), so per-task readings are weak.
**RG label-free line stopped.** Next: do free procedural verifiers (RG) give a model that is better *elsewhere* (BBH, GSM8K)?

## Review response (#106) — P2 confound; conclusion downgraded pending rg-confound
P1 FAIL and P2 PASS stand as pre-registered, but P2 confounds coverage with pair count/steps (VER 644 pairs vs LFC 372), and
P1 with count too (LF ~505 vs 372); ~80 of LF's wrong-label pairs come from tower_of_hanoi/rotate_matrix where every arm scores
0–10. The "label-free capped at own majority; coverage of contested items is the lever" reading is therefore an **exploratory
hypothesis**, not a confirmed conclusion. `../rg-confound/` (queued #106) adds count-matched arms VER372 and LF372 (2 seeds each).
Minor: the results.txt footer "pairs 47 / 81" lists step counts, not pairs; local LFC count 376 became 372 in the job.

## Update (#107): coverage reading withdrawn
rg-confound (conf.): at a matched 372 pairs, VER372 − LFC = +0.4 (C1 FAIL), LFC − LF372 = +1.1 (C3 FAIL), VER644 − VER372 = +4.8
(C2 PASS). P2's +5.2 was mostly pair count / steps, not contested-item coverage per se. Verifiers still yield more usable
pairs from the same items. Follow-up: `../rg-lfscale/` (3× unlabelled items, matched steps).
