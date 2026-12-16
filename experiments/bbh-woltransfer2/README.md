# bbh-woltransfer2: which part of the 6-task mixture carries the web_of_lies transfer?

## Why
Multi-task label-free PAL DPO on 6 BBH tasks (bbh-gated, bbh-gated2) raised web_of_lies — never trained — in 8/8 models (mean
+10). bbh-woltransfer (#81) found that neither boolean-only (B, −4.8) nor counting-only (C, −1.1) training carries it: by its
pre-fixed reading, the transfer "needs the multi-task mixture (or tracking)". Two candidates remain, plus a confound: the
mixture trains ~110 steps (final margin 16–17), single-task arms ~30 steps (margin 4–12), so amount of training may matter too.

## Design
- bbh-gated2/run.py unchanged except task sets and arms. Fresh gen seed 8211 on the train halves of the 6 IN tasks (tracking 5/7,
  object_counting, colored_objects, boolean, multistep), same labels/pairs/DPO+NLL recipe.
- **X1–X3** (train seeds 8221–8223): pairs from the mixture **minus tracking** (≈885 pairs, ~110 steps, 2 epochs — training
  amount matched to the full mixture).
- **T1–T3** (8224–8226): **tracking 5/7 only** (≈78 pairs; 6 epochs → ~30 steps, like woltransfer's single-task arms).
- Eval: greedy PAL on held halves of the 6 IN tasks + web_of_lies + navigate, BASE and 6 models. Modal L4, sequential.
- Unit check (#81): build_pairs on gated2's gen answers gives IN 963 / X 885 / T 78 pairs, X has no tracking, T only tracking.
  analyze.py tested on gated2 outputs renamed. Dry run passes.

## Prediction (written before any run)
Metric: held-out greedy PAL accuracy, seed-level gains vs BASE (strict parser as saved).
- **Validity:** X mean gain on counting ≥ +5; T mean gain on tracking 5/7 ≥ +15. An arm failing this is reported as uninterpretable.
- **H1 (mixture without tracking carries it):** X mean wol gain ≥ **+6** and ≥2/3 X seeds > 0. Predicted ~55%.
- **H2 (tracking carries it):** T mean wol gain ≥ **+6** and ≥2/3 T seeds > 0. Predicted ~25%.
- Reading fixed in advance: H1 PASS + H2 FAIL → multi-task (non-tracking) training of enough steps; H2 PASS + H1 FAIL → tracking
  carries it; both PASS → generic effect of training on several program-friendly tasks / tracking; both FAIL → needs the full
  mixture (interaction), or this fresh gen seed is unlucky (gated2 G arm as reference: +9.5 mean).
- Reported without criterion: navigate (W/T-type arms hurt it in gated2), other IN gains, cap hits, final margins, wol answered rate.

## Runs
Queued Modal `run.py 175` (JOB_MIN 160) in #81. Expected ~150 min, ≤$3.5 of the December credit.

Run 1 (Modal, 66 min, ~$1.29) completed. All arms valid; cap hits ≤2.4%. `analysis.txt` holds the full output.

## Results (#82, confirmatory)
- **Validity PASS:** X on counting +11.5 (≥+5); T on tracking 5/7 +49.9 (≥+15).
- **H1 PASS:** X web_of_lies +14.4/+3.2/+7.2, mean **+8.3**, 3/3 seeds > 0 (only X1 individually significant, p=.018).
- **H2 FAIL:** T web_of_lies −1.6/+4.8/−4.0, mean −0.3, 1/3 > 0.
- Reading fixed in advance → the web_of_lies transfer comes from multi-task non-tracking training of enough steps (104 steps,
  final margins 14–18). With bbh-woltransfer (#81: boolean-only −4.8, counting-only −1.1, ~30 steps) this says no single task
  carries it; the 4-task mixture does. Steps and task count are confounded (single-task arms trained fewer steps).
- Exploratory: **the mixture without tracking pairs HURTS tracking** (5 obj −10.1, 7 obj −10.9; X3 −16/−16, p≤.001; answered
  rate falls to 57–103/125). In gated2 the same mixture *with* 78 tracking pairs gave +41 → the tracking pairs are what protect
  and redirect tracking; other PAL tasks push a program style that breaks on tracking. Tracking-only training (36 steps,
  margins 32 = over-optimised) hurts navigate (−16, −5.6, −24) as W did in gated2; X leaves navigate alone (−1.1).
